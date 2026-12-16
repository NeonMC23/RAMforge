# R11.7 — Native Streaming Execution Integration

Date: 2026-12-16. Repository: RAMforge. Branch: `main`.
Initial HEAD: `6ab46ad3aa880c6f0faeb56ff0e0b60270ae5f3b` (clean; equal to
`origin/main`).

R11.7 connects the existing R11.3 asynchronous streaming runtime and R11.4
native expert boundary into the real `InferenceService` native generation
lifecycle, and coordinates the asynchronous expert cache with the R11.6 native
KV state cache through one `SharedMemoryBudget`.

This is a **real native execution integration increment**, not a new claim of
dense weight buffer streaming, dynamic per-layer expert binding, paged
attention, or VRAM transfer. Those remain blocked on missing public forgeCORE
capabilities documented in
[`FORGECORE_NATIVE_STREAMING_CONTRACT.md`](FORGECORE_NATIVE_STREAMING_CONTRACT.md).

## 1. Audit of the initial state

### 1.1 Git and dependency state

- RAMforge `main` clean at `6ab46ad`, equal to `origin/main`.
- forgeCORE remains pinned to
  `113d30febbec9542a14460d1033fd71aaea13908` in `Cargo.toml`/`Cargo.lock`; no
  direct `forge-sys`/`forge-staging`/llama.cpp/ggml dependencies; no `[patch]`
  override. The migration was not reopened and forgeCORE was not modified.
- R11.7 was not previously occupied in the roadmap; no identifier conflict.
- No untracked or modified pre-existing files were present at audit start.

### 1.2 What is connected to native inference vs still independent

| Component | State at audit | R11.7 action |
|---|---|---|
| ForgeCore model/context/decode/logits | Real native execution in `InferenceService` and CLI | Preserved |
| R11.0 `WeightStreamingManager` | Host GGUF cache; used as expert cache storage; dense native execution still uses ForgeCore/libllama mapping | Used through expert cache; dense weight handoff remains blocked |
| R11.2 `ExpertCacheManager` | Real expert slice cache; sync windows and async API existed | Wired into native decode via `ExpertBoundaryBridge` async path |
| R11.3 `AsyncWeightRuntime` | Real async storage-to-host workers; previously used only through async cache API/benchmarks | Now invoked by actual native routing demand inside `InferenceService::generate` |
| R11.4 `ExpertBoundaryBridge` | Native demand callback + static host-slab binding; not wired into `InferenceService`; handler used sync cache | Async bridge constructors, handler path, stats; integrated into `InferenceService` lifecycle; static placement exposed through service |
| R11.5 `KvCacheManager` | Host paged KV memory manager; no native paged KV contract | Unchanged; native paged KV remains blocked |
| R11.6 `NativeKvStateCache` | Native sequence-state snapshot export/import in `InferenceService::generate` | Preserved and now shares one budget/cache lifecycle with the async expert cache |

### 1.3 Why this objective was selected

- **Dense weight streaming (A):** blocked at pinned forgeCORE `113d30f`. There is
  no public caller-buffer handoff for dense tensors/layers, no layer/tensor
  consumption boundary, and no safe external buffer lifetime/rollback contract.
  `read_tensor_bytes` is copy-out; mapping page release/prefetch are OS hints.
- **Async lifecycle (B/C):** achievable and genuinely useful now. The R11.4
  bridge's callback can invoke the R11.3 async cache API during actual native
  decode, and the bridge/cache can be owned and lifecycled by
  `InferenceService`.
- **MoE expert execution (B):** actual native routing observations now drive
  asynchronous cache requests; explicit static expert placement is exposed
  through the service and native consume counters prove actual `MUL_MAT_ID`
  consumption of selected slices. Full dynamic per-layer streamed-expert
  consumption remains blocked because the safe public `ExpertDemandHandler`
  trait has no context/binding handle during decode.
- **Paged KV (D):** blocked; forgeCORE has no external paged KV block table or
  attention buffer contract.
- **Shared orchestration (C):** one `SharedMemoryBudget` now spans the live
  async expert cache/staging and the R11.6 native KV snapshot cache during real
  generation, with zero-residue cleanup evidence.

## 2. Implementation delivered

### 2.1 Async native expert boundary (`expert_boundary.rs`)

- Added `ExpertBoundaryBridge::new_with_budget(model_path, cache_config,
  SharedMemoryBudget)` so the sync bridge can share a caller-owned budget.
- Added `ExpertBoundaryBridge::new_async_with_budget(model_path, cache_config,
  AsyncStreamingConfig, SharedMemoryBudget)` which constructs
  `ExpertCacheManager::new_async` over the shared budget/source and wraps it in
  the same bridge.
- `BridgeHandler::on_expert_demand` now checks `manager.has_async_runtime()`:
  - synchronous mode keeps the existing `begin_expert_window` path;
  - asynchronous mode calls `begin_expert_window_async_detailed(demand)`, so
    actual native routed-expert demand submits tickets to the R11.3 worker pool,
    waits for bounded completion, pins the resulting expert window and retains
    the existing release callback semantics.
- `ExpertBoundaryStats` gained additive serde-default fields:
  `async_demand_windows`, `async_requests`, `async_joined_requests`,
  `async_load_ns_total`.
- Added `async_streaming_stats()` and `has_async_runtime()` accessors.
- Existing sync constructors/handler behavior, static placement, failure
  injection and close semantics remain compatible.

### 2.2 InferenceService integration (`inference_service.rs`)

Added service APIs:

- `with_expert_boundary(Arc<ExpertBoundaryBridge>)` and
  `expert_boundary()`;
- `expert_boundary_stats()`;
- `bind_static_experts(layer, experts)` (explicit caller selection; no invented
  routing prediction);
- `expert_bindings()` and `expert_lifecycle_state()` for truthful native
  consumption/event readback;
- existing `routing_observations()` remains available for baseline routing
  selection.

Lifecycle behavior:

- `load()` verifies the attached bridge model identity against the loaded
  ForgeCore model and fails explicitly on mismatch.
- `create_session()` opens the native context, then installs
  `bridge.handler()` on the context **before** any decode. This makes every
  subsequent real `generate` decode invoke the native pre-layer expert demand
  callback.
- Handler/window ownership follows the session: session replacement/unload
  drops the handler, whose `Drop` cancels any leaked active windows;
  `bridge.close()` later drains the R11.3 workers/weights and reports shutdown.
- On GPU plans forgeCORE rejects the CPU-only expert boundary handler
  explicitly; no silent CPU fallback is added.

### 2.3 Native execution benchmark (`native_execution_bench.rs`) and CLI

New runtime benchmark and CLI command:

```bash
ramforge moe native-exec-bench MODEL \
  --prompt "The capital of France is" \
  --context 256 --batch-tokens 64 --threads 4 --max-tokens 1 \
  --ram 1GiB --cache 256MiB --staging 8MiB --workers 2 \
  --queue-capacity 64 --kv-cache 32MiB --static-experts 2 \
  --failure-layer 2 --no-repack --no-prefetch --json
```

The benchmark runs real `InferenceService` generation:

1. **Baseline:** no bridge/KV cache, with ForgeCore routing observation enabled;
   captures greedy output and actual per-layer routing observations.
2. **Shared setup:** one `SharedMemoryBudget`; async `ExpertBoundaryBridge`
   (R11.3 runtime + R11.2 cache) and R11.6 `NativeKvStateCache`.
3. **First integrated run:** real generation with async demand handler,
   optional static placement of actual baseline-observed experts, native KV
   snapshot storage; captures boundary/async/lifecycle/KV/budget/binding state
   and native consume counts.
4. **Second integrated run:** fresh model load/context with the same caches;
   restores native KV prefix, reuses expert cache under pressure, optionally
   rebinds static experts; verifies output equivalence and non-zero
   `prompt_reused_tokens`.
5. **Cancellation:** `generate` with a pre-set cooperative cancel flag; verifies
   `Cancelled`, zero active windows and released window lifecycle.
6. **Injected failure:** sets a fault at a routed layer; verifies native decode
   aborts with the injected error, service returns to `Ready`, `demand_failures`
   increments and zero active windows remain.
7. **Cleanup:** closes expert bridge (worker join/staging release/weights clear),
   shuts down native KV cache, verifies KV accounting and shared-budget zero
   residue.

## 3. Ownership, lifetime and memory guarantees

- **Expert handler windows:** created on actual native `on_expert_demand`;
  stored in the handler; completed or cancelled on `on_expert_release`. Native
  abort/retry/cancel invokes `Cancelled`, and handler drop cancels leftovers.
  Async loads reserve/publish cache/budget in the R11.3 runtime; staging buffers
  are per-worker exclusive and bounded by `workers * staging_bytes`.
- **Static bindings:** `bind_static_experts` loads/pins selected routed experts
  from the RAMforge cache, copies validated slices into native/model-owned
  aligned host slabs, then completes the cache window. Native `expert_bindings`
  `consume_count` proves actual `MUL_MAT_ID` consumption of those copied slices.
  Native slab bytes are separate from RAMforge `MemoryBudget`.
- **R11.6 KV cache:** unchanged ownership: snapshot export reserves budget before
  native copy; immutable `Arc<SeqState>` entries are pinned by leases during
  import; corrupt/mismatch restores fail open to full prefill; shutdown releases
  exactly once.
- **Shared budget:** both managers charge the same `SharedMemoryBudget`
  (`weight_stream:*` / `experts` / `staging` and `kv:native_state:*` /
  `kv_cache`). The benchmark snapshot observed all three categories together:
  `experts=267,632,640`, `staging=25,165,824`, `kv_cache=1,383,132` bytes within
  a 1,073,741,824-byte total budget. No parallel ledger was added.
- **Cleanup:** budget before final cleanup was 291,117,788 bytes; closing the
  expert bridge released async staging/workers/weights and shutting down the KV
  cache released 1,383,132 bytes; final budget was 0 bytes with KV accounting
  true before and after shutdown.

## 4. Exact forgeCORE APIs consumed

Through the safe adapter only (no direct `forge-sys`/FFI changes):

- `ForgeCoreModel::{load* / open_context / metadata / path}` and context
  routing observations used for baseline actual-routing selection;
- `Context::{set_expert_demand_handler, clear/drop, decode, logits,
  synchronize, memory().clear}`;
- `Context::{bind_expert_slices, unbind_all_experts (test), expert_bindings,
  expert_lifecycle_state, expert_boundary_events/summary}` via R11.4 adapter;
- `Context::{seq_state_size, export_seq_state, import_seq_state}` via R11.6
  adapter;
- `Model::{expert_info, expert_tensors}` via R11.4 bridge binder.

No forgeCORE dependency revision change and no forgeCORE/native source edits.

## 5. Real-model validation evidence

Raw machine-readable evidence:
[`results/deepseek_native_streaming_execution.json`](results/deepseek_native_streaming_execution.json).

**Model:** DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (10,364,416,768 B), CPU,
4 threads, context 256, batch 64, prompt `"The capital of France is"` (6 tokens),
max 1 generated token, shared budget 1 GiB, expert cache 256 MiB, 2 async
workers, queue 64, per-worker staging 8 MiB, native KV cache cap 32 MiB,
static placement of 2 actual baseline-routed layer-1 experts `[4, 8]`,
injected failure at layer 2.

Observed:

- **Output equivalence:** baseline, first integrated run and second integrated
  run all produced greedy token `[8913]` (`" Paris"`). No native output change
  from the handler/cache/KV integration.
- **Actual routing/async participation:** first run had 52 demand windows
  (2 native forwards due split KV prefix prefill), 52 successes, 0 failures,
  700 async requests, 698 completed loads, 0 failed, 0 worker panics, peak
  running workers 2, peak staged buffers 2 (16,777,216 B), 696 staging buffer
  reuses, 3,988,717,568 GGUF file-interface bytes loaded, 655 cache evictions.
- **Static native consumption proof:** layer-1 experts `[4, 8]` were copied into
  native host slabs (`12,615,680` bytes across 6 tensor bindings); all 6
  bindings had `consume_count > 0` after the first run (expert 4 consumed once,
  expert 8 twice), proving native `MUL_MAT_ID` used those streamed slices. The
  second run restored the KV prefix and decoded only the last prompt token, so
  only 3 of 6 bound slices were consumed on that shorter decode path; this is
  reported honestly and not hidden.
- **Native KV reuse:** first run stored one native sequence snapshot
  (1,383,132 B); second fresh model/context restored 5 prefix tokens
  (`prompt_reused_tokens=5`, restore succeeded 1, lookups/hits 2/1), while
  sharing the budget with expert/staging charges.
- **Cancellation:** `returned_cancelled=true`; 104 cumulative demand windows
  completed/released, `active_windows=0`, no leaked pins.
- **Failure injection:** layer 2 injected failure aborted native decode with the
  injected error; service returned to `Ready`; cumulative `demand_failures=1`,
  native lifecycle showed `failed_windows=1`, `aborted_executions=1`,
  `active_windows=0`.
- **Cleanup:** async runtime joined both workers, released 16,777,216 B staging,
  `remaining_in_flight=0`, `worker_panics=0`, shutdown complete; KV shutdown
  released its entry/bytes and repeated=false; KV accounting true before/after;
  shared budget 291,117,788 → 0 bytes.

**Category note:** these are real native inference integration measurements,
not a sustained throughput benchmark. Loading unique expert slices through
RAMforge's GGUF async cache while native baseline uses the model mapping adds
real copy/read work (first run prompt ~14.26 s vs baseline ~3.83 s under warm
page cache with non-strict prompt batching); no performance improvement is
claimed. The point proven is safe, bounded, correct native lifecycle
integration and truthful consumption/residency reporting.

### Qwen2.5-1.5B fast regression

Existing R11.6 real-model tests (`native_kv_state_real`: native snapshot
restore, `InferenceService` cross-context restore, corrupt snapshot fallback)
were rerun on Qwen2.5-1.5B-Instruct Q4_0; all 3 passed with equivalent output
and zero residual budget. This confirms R11.7 InferenceService/expert-boundary
changes did not regress the R11.6 dense native KV path.

## 6. Tests and checks

- Unit: `expert_boundary::tests::async_handler_bridge_uses_r11_3_runtime_and_cleans_up`
  covers async demand/release, async runtime stats, injected failure cleanup,
  worker shutdown and zero budget.
- Unit: existing sync expert-boundary handler tests still pass unchanged.
- Opt-in real integration: `native_streaming_execution_real.rs` runs the full
  DeepSeek benchmark above and asserts output parity, async participation,
  static consume proof, KV reuse, cancellation, failure cleanup, accounting and
  zero budget.
- Full workspace: `cargo test --workspace` — **1,212 passed / 0 failed / 95
  ignored**, exit 0.
- Real DeepSeek integration test:
  `native_streaming_execution_real` — 1 passed / 0 failed, exit 0.
- Qwen regression: `native_kv_state_real` — 3 passed / 0 failed, exit 0.
- CLI evidence command (`moe native-exec-bench ... --json`) exited 0 with
  `verification_passed=true`.
- Targeted clippy (`ramforge-runtime`, `ramforge-cli`) exited 0 with no new
  warnings in the new/modified code; pre-existing unrelated warnings remain
  separate. `git diff --check` is clean.

## 7. Limitations and remaining blockers

- **Unbound live expert bytes are not consumed by native compute.** Actual
  native routing callbacks drive real async cache loading/pinning/eviction and
  output-equivalent execution, but native `MUL_MAT_ID` still reads model storage
  for slices not explicitly statically bound. Only static bindings have native
  consume-count proof.
- **Dynamic per-layer binding unavailable safely.** Safe `ExpertDemandHandler`
  has no context/binding operation while `decode` holds the context. Callback-
  scoped binding exists only at native/raw-FFI level in forgeCORE tests.
- **Dense weight streaming remains blocked.** No caller-owned dense tensor/layer
  buffer handoff into live graph.
- **Paged KV attention remains blocked.** R11.5 host paged KV manager remains
  unused by native attention; R11.6 snapshots are opaque contiguous native
  serialize/restore, not block paged attention.
- **No GPU/VRAM claim:** expert boundary requires CPU model execution at pinned
  forgeCORE; GPU plans reject the handler explicitly. No device transfer,
  residency, or compute/I/O overlap claim.
- **Synchronous callback boundary:** native demand/release callbacks are
  synchronous on the decode thread; the async runtime parallelizes per-layer
  expert reads within the callback and the caller waits before native compute.
  There is no within-layer lead time or prefetch benefit claim.
- **Capacity sizing matters:** a native demand window pins all unique selected
  experts for that layer across the current batch. Multi-token prompts can
  exceed a small cache capacity or async queue; R11.7 surfaces explicit errors
  (window capacity/backpressure) and aborts cleanly. CLI defaults were increased
  to 256 MiB cache / 1 GiB shared budget / queue 64 for multi-token MoE prompts;
  callers remain responsible for sizing.
- **Cancellation granularity:** cancellation is cooperative between decode
  steps; a native decode in progress cannot be interrupted mid-graph from
  RAMforge.
- **Benchmark scope:** DeepSeek single-token generation, short prompt, warm
  page cache; not a sustained throughput benchmark; loaded bytes are file-
  interface bytes, not proven physical SSD reads.
- **Unrelated pre-existing warnings** remain in workspace clippy output.

## 8. Recommended next milestone

**R11.8 — forgeCORE dynamic native streaming contract integration (blocked on
an external forgeCORE API update):** obtain a public safe callback-scoped expert
binding API and dense host-buffer/layer handoff contract (see companion document),
then make native `MUL_MAT_ID` consume per-layer actual-demand streamed experts
without static prediction and make dense layer execution consume R11.0/R11.3
buffers with explicit buffer lifetime, synchronization, cancellation and
rollback. Until that forgeCORE change exists, the strongest RAMforge-only
increment is tuning/lifecycle integration around the existing async boundary
(e.g., bounded prefetch hints, capacity/backpressure policy, multi-sequence
expert/KV coordination) without claiming native consumption it does not have.
