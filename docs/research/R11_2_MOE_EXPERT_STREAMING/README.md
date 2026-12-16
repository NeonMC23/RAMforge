# R11.2 — MoE Expert Streaming, Cache & Prefetch Engine

R11.2 builds a runtime expert-cache subsystem on top of the R11.0
`WeightStreamingManager`. It delivers working host-RAM expert caching, bounded
speculative prefetch policies, a routing-to-streaming boundary, shared budget
pressure reporting, deterministic trace benchmarks and CLI inspection. It does
not claim native/ForgeCore expert execution, live routing integration or VRAM
expert residency.

## 1. Baseline audit

### 1.1 How MoE models and experts are represented

| Surface | Where | What is real | Limits |
|---|---|---|---|
| Architecture detection | `model_architecture.rs` | `inspect_architecture` classifies `Dense`, `MixtureOfExperts`, `Unknown` from GGUF `expert_count` / `expert_used_count` | Metadata only; routed fraction is not a complete active-parameter ratio |
| Expert accounting/layout | `capacity.rs`, `moe_routing.rs` | `expert_accounting`, `expert_layout`: routed (`*_exps` / `.expert`), shared (`*_shexp` / `shared_expert`) and other bytes; per-layer uniform per-expert arithmetic | GPUs/CPU execution not proven; names/bytes are metadata arithmetic |
| Expert slice resolution | R11.0 `weight_streaming::resolve_weight_unit` + new `expert_cache::ExpertCatalog` | Real descriptor-derived `(layer, expert)` segments: down/gate/up slices; validates outermost dimension equals `expert_count` and byte divisibility; split-shard virtual offsets supported | Uniform expert layout per layer required; 177B architecture execution remains unsupported |
| Expert mapping/page metadata | `moe_routing::expert_byte_ranges` (ForgeCore mapping based) | Mapping ID/generation, file path, page bounds for selected experts | Native page API is whole-tensor, not expert-row/prefetch/movement |
| Routing metadata | ForgeCore `ExpertRoutingObservation` copied read-only from CPU `ffn_moe_topk` | Real selected expert ids for completed single-token decode steps; prompt rows are partial/only first token; bounded buffer/counters | CPU-only, observation is after routing and immediately before `MUL_MAT_ID`; not a pre-decode oracle and not wired into cache |
| Routing simulations | `moe_routing::aggregate_routing`, `plan_expert_residency`, `simulate` | Theoretical LRU/offline-frequency hit rates over observed trace | Do not move data or prove residency |
| Actual execution | Legacy CPU dense executor (`llama`/`qwen2`), ForgeCore static model/context and static layer staging | Dense legacy CPU layer streaming and ForgeCore static execution/staging are real | No MoE expert streaming execution; no dynamic expert movement; no controlled SSD-to-VRAM path; `qwen4exp` 177B is inspect/read-only |

Existing measured routing evidence (see
`docs/handoff/MOE_EXPERT_RESIDENCY_2026-11-25.md`) came from a real
DeepSeek-Coder-V2-Lite CPU decode run with `--routing-observe`: 1,639 complete
single-token decode observations across 26 MoE layers, 6 selected experts per
layer, 25.79% consecutive-token overlap and broad expert popularity. Those were
read-only observed indices, not cache movement and not a pre-decode oracle. R11.2
does not re-run full DeepSeek inference; its benchmarks are trace-driven and its
boundary conversion is validated on explicit `ExpertRoutingObservation` inputs.

### 1.2 What R11.2 can do without forgeCORE changes

- Inspect stable expert identities and per-layer/per-expert byte sizes.
- Perform real bounded GGUF reads for selected experts into host RAM, charged to
  the shared `MemoryBudget` through the R11.0 manager.
- Pin active execution-window experts, protect them from eviction, release or
  roll them back, and handle concurrent window requests.
- Run deterministic trace-driven cache/prefetch workloads and report actual
  file-interface bytes and process `/proc/self/io` deltas.
- Convert a complete read-only CPU `ExpertRoutingObservation` into a
  `ExpertDemand` for the boundary interface.

It cannot yet make a live graph consume streamed experts, prefetch with real
within-layer lead time, transfer experts to VRAM, or execute `qwen4exp`.

## 2. Implementation

### 2.1 Shared memory budget foundation — `shared_budget.rs`

`SharedMemoryBudget` wraps one exact `MemoryBudget` in a mutex for concurrent
tier access. It exposes pressure (`used_bps`, `MemoryPressureState`) and a
category snapshot derived from deterministic charge-name conventions:

- `ModelWeights` — `weight_stream:*:unit:layer:*` / `tensor:*`;
- `Experts` — `weight_stream:*:unit:expert:*`;
- `Staging` — `weight_stream:*:staging`;
- `KvCache` — `kv:*` (ready for future KV allocations);
- `Other`.

`MemoryBudget` remains the single accounting authority; category bytes are a
view, not a second ledger. Host RAM is enforced by the real budget. Device VRAM
is owned by forgeCORE and is not charged or faked as RAM. General model weights
and experts can be loaded through the same `WeightStreamingManager`, so
resident capacity, staging buffer and charges are shared.

### 2.2 Expert cache manager — `expert_cache.rs`

- **Identity:** `ExpertId { model, layer, expert }`; `model` is the stable
  model fingerprint (`model_file_fingerprint`, path/size fallback).
  `ExpertCatalog` validates layers, experts and per-expert bytes from R11.0
  expert resolution.
- **Residency states:** `StorageBacked`, `LoadingHost` (transient during a
  read), `HostResident`, `InUseHost` (one or more active window references).
- **Integration:** `ExpertCacheManager` owns one `WeightStreamingManager`; it
  stores no duplicate expert tensors or separate budget. `ensure_weight_unit`
  loads general tensor/layer units through the same manager.
- **Windows:** `begin_expert_window` validates demand, pre-checks capacity
  including other pinned experts, protects already-resident requested experts
  before loading missing ones, pins all selected experts with a counted
  reference, and returns a consumed-on-release `ExpertWindowToken`.
  `complete_expert_window` releases pins and retains cache entries.
  `cancel_expert_window` releases pins and evicts units first loaded by that
  window when no other window references them.
- **LRU and safety:** eviction is the R11.0 `WeightStreamingManager` LRU; R11.0
  pin protection was extended to reference counts. Logical pins are not CUDA
  pinned memory. `evict_expert` refuses experts in active windows.
- **Failure cleanup:** reads/allocations that fail mid-window drop partial
  buffers and release charges; previously loaded new units are rolled back and
  pins released. No partial window is left active. `close` cancels active
  windows, releases pins, accounts discarded prefetch units as waste, drops all
  resident data and releases the staging charge.
- **Concurrency:** manager state and shared budget are mutex-protected. Four
  concurrent request threads are covered by a unit test; completion/close
  leaves zero active windows and zero budget charges.

### 2.3 Prefetch subsystem

Policies (`PrefetchPolicy`) are selectable per config/CLI:

- `DemandOnly` — no speculative reads.
- `RecentReuse` — candidates are deduplicated experts from recent observed
  demand windows (`history_windows`), most recent first.
- `Frequency` — candidates are observed experts with demand count at least
  `min_demand_count`, ranked by frequency desc then layer/expert.
- `Lookahead` — candidates are experts from caller/trace-supplied future
  `ExpertDemand` windows, bounded by `lookahead_windows`; prioritized by
  closest window.

No policy invents future expert selections. Lookahead uses only explicitly
provided future identities; in the trace benchmark these are trace-oracle
identities and are labelled trace-driven. Bounds:

- `max_prefetch_units` and `max_prefetch_bytes` bound a run;
- `max_cache_fraction_bps` caps speculative residency as a fraction of the
  shared cache capacity;
- prefetch never evicts resident entries to make room; if shared capacity,
  fraction cap or shared budget headroom is insufficient, the candidate is
  skipped and counted (`skipped_capacity` / `skipped_budget` /
  `skipped_unit_limit` / `skipped_byte_limit`);
- cancellation is checked before every candidate via `AtomicBool`; exit is
  clean with partial loaded units tracked.

Prefetch usefulness/waste: a prefetched unit is `useful` when a demand window
hits it before it is discarded; it becomes `wasted` when evicted before demand
use or discarded unused at `close`. Pending unused bytes are reported separately
before close.

### 2.4 Routing-to-streaming boundary

The caller/backend-facing interface is:

```rust
ExpertDemand { layer, experts, provenance, source }
manager.begin_expert_window(source, shared_budget, demand) -> ExpertWindowToken
manager.complete_expert_window(token) -> ExpertWindowCompletion
manager.cancel_expert_window(shared_budget, token) -> ExpertWindowCompletion
```

- `ExpertDemand::from_routing_observation` accepts only complete, valid
  single-token `ExpertRoutingObservation` values and labels them
  `NativeRoutingObservation`; incomplete/invalid observations are rejected.
- `begin` performs demand loading, pins the selected experts for the execution
  window and returns the per-window report; errors propagate with rollback.
- `complete` releases pins; `cancel` releases pins and rolls back newly loaded
  units.
- This boundary is validated independently by unit tests and the trace runner.
  **It is not connected to native model routing.** Native execution does not yet
  call it, and no inference output/residency claim is made.

### 2.5 Deterministic trace workloads and CLI

`generate_deterministic_trace` / `generate_deterministic_trace_for_layers`
create reproducible scripted windows for `RepeatedReuse`, `HighChurn`,
`CachePressure` and `Mixed` with a fixed LCG and seed. They are explicitly
`TraceOrigin::DeterministicSynthetic` / `DemandProvenance::TraceDriven`.

CLI commands:

```bash
ramforge moe catalog MODEL --json
ramforge moe bench MODEL --workload repeated-reuse|high-churn|cache-pressure|mixed \
  --tokens 12 [--layers 1,3] [--experts-per-window 2] --seed 7 \
  --ram 128MiB --cache 40MiB --staging 8MiB \
  --policy demand-only|recent-reuse|frequency|lookahead \
  [--lookahead 1 --max-prefetch-units 2 --max-prefetch-bytes 16MiB] \
  [--history-windows 4 --min-demand-count 2 --max-cache-fraction-bps 8000] \
  [--cancel-after-windows N] [--include-windows] --json
```

The report includes demand hit/miss/load latency/evictions, prefetch loaded /
useful / wasted bytes and limits, storage-interface bytes, process `/proc/self/io`
deltas, budget before/after close, pressure and cache snapshot. `--json` gives
the full bounded structured report.

## 3. Research-informed engineering

These are design references, not implementation specifications:

- **MoEShift / LES-style expert lookahead and scheduling:** motivates separating
  expert identification from demand and prioritizing bounded prefetch. Our
  `Lookahead` policy consumes explicit future identities, but real native routing
  provides no within-layer lead time (top-k completes just before `MUL_MAT_ID`)
  and no expert-granular movement, so live lookahead remains blocked.
- **FlexGen multi-tier offloading:** motivates one shared budget, explicit
  staging and bounded buffers. R11.2 implements shared host budget/pressure and
  bounded staging but not GPU offload scheduling or compute/I/O overlap.
- **PowerInfer activation locality/hot-cold placement:** motivates frequency
  policy and hot-expert retention. Expert popularity across tokens is broad and
  workload-dependent, so frequency is bounded and speculative; activation-sparse
  compute is not part of this milestone.
- **LLM in a Flash selective loading / reduced flash traffic:** motivates
  expert-granular selective reads, staging reuse and explicit read accounting.
  Our prefetch waste benchmark shows speculative reads can hurt under churn;
  lookahead helps only when valid future identities and cache headroom exist.
- **Mixtral-Offloading expert placement/streaming:** motivates stable expert
  identities and pin/release windows, but its placement/execution assumptions
  require native graph/buffer control that the pinned ForgeCore/native path does
  not expose; R11.2 therefore stops at host-RAM residency and prefetch planning.

## 4. Validation evidence

Raw JSON is in [`results/`](results/).

### 4.1 Unit and integration coverage

`expert_cache` tests cover: metadata-only catalog/stable identity, routing
observation validation, window pin reference counting/shared windows,
capacity-pressure protection, cancel rollback/shared pin preservation, read
failure rollback with intact pre-existing cache, lookahead useful/waste/cancel
behavior, prefetch byte/unit/capacity/budget backpressure, recent/frequency
policies using only observed experts, deterministic reproducible trace and
budget-bounded runner, general-weight + expert shared budget/category accounting,
prefetch failure propagation/accounting, and four-thread concurrent windows.

### 4.2 Real model evidence

| Scenario | Windows | Demand requests / hit rate | Bytes loaded (demand) | Evictions | Prefetch loaded/useful/wasted | Storage-interface bytes | Peak budget / total / after close |
|---|---:|---:|---:|---:|---|---:|---|
| DeepSeek repeated-reuse, demand-only (`seed=7`, layer 1, 12 tokens) | 12/12 | 24 / 83.3% | 24.06 MiB | 0 | 0 / 0 / 0 | 24.06 MiB | 32.06 / 128 / 0 MiB |
| DeepSeek repeated-reuse, lookahead 1 | 12/12 | 24 / 91.7% | 12.03 MiB | 0 | 2 / 2 / 0 (12.03 MiB useful) | 24.06 MiB | 32.06 / 128 / 0 MiB |
| DeepSeek high-churn, demand-only (`seed=11`, 6 tokens) | 6/6 | 12 / 0% | 72.19 MiB | 2 | 0 / 0 / 0 | 72.19 MiB | 68.16 / 256 / 0 MiB |
| DeepSeek high-churn, lookahead 1 | 6/6 | 12 / 50.0% | 36.09 MiB | 2 | 6 / 6 / 0 (36.09 MiB useful; 4 capacity skips) | 72.19 MiB | 68.16 / 256 / 0 MiB |
| DeepSeek cache-pressure demand-only (`seed=17`, layers 1,2, 9 tokens) | 18/18 | 36 / 0% | 216.56 MiB | 34 | 0 / 0 / 0 | 216.56 MiB | 20.03 / 64 / 0 MiB |
| DeepSeek high-churn frequency under pressure (`seed=23`, layers 1,3, 20 tokens, 32 MiB cache) | 40/40 | 80 / 2.5% | 430.03 MiB | 78 | 6 / 1 / 5 (29.91 MiB loaded, 24.92 MiB wasted, 83.3% waste) | 459.94 MiB | 39.97 / 256 / 0 MiB |
| DeepSeek high-churn recent-reuse under pressure (same trace/cache) | 40/40 | 80 / 1.25% | 435.02 MiB | 79 | 6 / 0 / 6 (29.91 MiB loaded, 29.91 MiB wasted, 100% waste) | 464.92 MiB | 39.97 / 256 / 0 MiB |
| DeepSeek lookahead cancellation after 2 completed windows | 2/4 cancelled | 4 / 50.0% | 12.03 MiB | 0 | 2 / 2 / 0 (cancellation stops before further prefetch) | 24.06 MiB | 32.06 / 128 / 0 MiB |
| Qwen3.8-177B selective experts (`seed=5`, layers 0 & 47, 4 tokens, 32 MiB cache) | 8/8 | 16 / 68.75% | 9.40 MiB | 0 | 11 / 11 / 0 (20.68 MiB useful; 3 capacity skips) | 30.08 MiB | 34.08 / 128 / 0 MiB |

Notes:

- DeepSeek-Coder-V2-Lite catalog: `deepseek2`, model id
  `fnv1a64:651218c9f62095b5:size=10364416768`, 64 experts / 6 used, 26 MoE
  layers, 1,664 layer-expert pairs, 9,527,361,536 routed bytes; per-expert size
  is 6,307,840 B on layer 1 and 5,226,496 B on layer 3.
- Qwen3.8-177B catalog: `qwen4exp`, model id
  `fnv1a64:101ce91c809f2eb5:size=80086292992`, 48 MoE layers, 512 experts /
  10 used, 24,576 layer-expert pairs, 48,444,211,200 routed bytes, uniform
  1,971,200 B per expert/layer. Selective reads touch both shards. Execution
  remains unsupported; no inference is claimed.
- Qwen2.5-1.5B weight regression (`qwen1_5b_weight_regression.json`):
  `ramforge io weights` layer 0/1/0 with 32 MiB cache, 64 MiB staging: 3 loads,
  2 evictions, 79,024,128 bytes read, peak budget 93,450,240 B, after close 0.
- `storage_interface_bytes_read` is bytes requested through `GgufDataSource`
  (logical file interface; may be served by OS page cache).
  `process_storage_read_bytes` is the optional process-wide `/proc/self/io`
  `read_bytes` delta; it was nonzero on several runs (for example 194,437,120 B
  cache-pressure, 69,771,264 B high-churn, 34,447,360 B 177B selective read) and
  zero on already-cached runs. Page cache was not dropped, so this is
  observational evidence, not a cold-device throughput benchmark.
- Mean demand load latency is collected per run (reported in JSON as
  `demand_load_ns`; typical observed means are ~19–27 ms per expert under these
  trace runs), but is not a performance claim because page-cache state varies.

## 5. Working, trace-driven, metadata-only, blocked

**Fully implemented / validated**

- Shared budget wrapper/pressure/category view; R11.0 pin refcount extension.
- Expert catalog (stable model/layer/expert identity, per-layer expert bytes).
- Host-RAM expert cache integrated with `WeightStreamingManager`: demand load,
  logical pin windows with reference counts, LRU eviction protection, explicit
  eviction refusal for in-use experts, reuse of staging, exact cleanup,
  concurrent request safety, failure/cancellation rollback.
- Prefetch policies DemandOnly/RecentReuse/Frequency/Lookahead with unit/byte/
  cache-fraction/budget backpressure, cancellation, useful/waste accounting.
- Routing-to-streaming boundary API and complete-routing-observation conversion.
- CLI `moe catalog` and `moe bench`.

**Trace-driven only**

- All cache/prefetch benchmark workloads are deterministic synthetic traces
  (fixed seed), not live model routing or inference. Lookahead hints are trace
  oracle identities. Hit rates, latencies and prefetch usefulness describe cache
  behavior on those traces only.

**Metadata-only / real-read-only**

- 177B catalog and selective expert reads are real GGUF metadata/slice reads;
  architecture execution, tokenizer/routing quality and full model load are not
  validated or claimed.

**Native/forgeCORE blockers**

- No live-graph expert buffer override, no per-layer boundary hook, no routing
  callback before `MUL_MAT_ID`, no dynamic expert movement, no per-expert
  transfer/cancel contract, no physical expert residency observation, no static
  tensor-override exposure. See
  [`FORGECORE_EXPERT_STREAMING_CONTRACT.md`](FORGECORE_EXPERT_STREAMING_CONTRACT.md)
  and the R11.0 contract.

**Remaining limitations**

- Prefetch is synchronous and bounded; no asynchronous overlap with compute.
- Prefetch never evicts resident entries and has no admission priority for
  competing tiers beyond budget/capacity caps.
- Request concurrency is mutex-serialized around the shared cache/budget.
- Host page cache is uncontrolled; no cold-cache/O_DIRECT claim.
- No KV cache allocation is performed yet; `SharedMemoryBudget` reserves the
  `kv:*` category foundation only.

## 6. Recommended next mission

**R11.3 — forgeCORE expert boundary and static MoE placement contract**: get
forgeCORE to expose static selected expert/tensor placement (CPU/GPU) and a
pre-layer expert-demand boundary that can call the RAMforge interface, with
completion/error/cancel semantics and observable assignment. Once real
DeepSeek decode can pause at layer boundaries and prove binding/rollback, extend
to dynamic expert movement for selected experts and then investigate whether
history-based prefetch has enough lead time to reduce measured wait.
