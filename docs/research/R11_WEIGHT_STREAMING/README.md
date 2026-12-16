# R11.0 — Intelligent Weight Streaming Foundations

R11.0 establishes a bounded, honest foundation for three-tier weight streaming
in RAMforge. It audits the existing streaming paths, defines ownership between
RAMforge and forgeCORE, and implements a real SSD-to-RAM weight-unit cache with
explicit residency states, managed budget accounting, reusable staging, MoE
expert slicing, failure cleanup and an executable CLI validation surface.

It does **not** claim controlled SSD-to-VRAM streaming or live weight replacement
in ForgeCore: the pinned forgeCORE/native substrate has no contract to consume
streamed weights inside a live graph. Those requirements are specified in
[`FORGECORE_INTEGRATION_CONTRACT.md`](FORGECORE_INTEGRATION_CONTRACT.md).

## 1. Baseline audit

Three real weight-access paths existed before R11.0:

| Path | Where | What is real | Boundary / limitation |
|---|---|---|---|
| Legacy CPU layer streaming | `streaming_model.rs`, `layer_cache.rs`, `layer_read.rs`, `streaming_overlap.rs` | Bounded GGUF reads under `MemoryBudget`, compact quantized resident layers, bounded LRU layer cache, exact adjacent-range coalescing, reused grouped-read buffer, optional next-layer read/compute overlap | Legacy CPU executor only (`llama`/`qwen2` dense layouts); token-serial; not ForgeCore/GPU; decoded-layer cache bypass in overlap path; no MoE execution |
| ForgeCore static staging | `inference_service.rs`, `host_staging.rs`, `forge_core` / `forge-staging` | Static whole-layer placement, pinned/direct host reads, pending/commit/abort/replace lifecycle, explicit host/device transfer primitives with wait/query/cancel | CUDA whole-layer staging only; commit requires graph invalidation and quiescence; no live tensor/layer/expert replacement; no general transfer/compute overlap; native reports no physical residency |
| OS page controls and mmap | ForgeCore adapter / native pin | mmap/no-prefetch loading, model/tensor page sampling (`mincore`), advisory page release/prefetch | OS paging is not controlled streaming; page release/prefetch are hints; no caller-owned bounded weight window consumed by a graph |

The R9 movement matrix still applies: weights/tensors/KV/expert movement during
execution is unsupported at the pin; legacy CPU layer movement is validated;
forge-staging buffers support verified explicit transfers but not a general
decode overlap contract.

The local 177B target is a `qwen4exp` mixture-of-experts model whose execution
is unsupported (both legacy and ForgeCore) and whose quantization mix includes
formats rejected by the legacy execution gate (`IQ2_S`, `IQ3_S`, `IQ4_NL`). It
is an inspection and streaming-primitive validation target, not an execution
target yet.

## 2. Three-tier architecture and ownership

| Tier | Owner | Backing / mechanism | Live streaming in R11.0 | Explicit limits |
|---|---|---|---|---|
| Storage (SSD/HDD) | RAMforge `GgufDataSource`; OS owns page cache | GGUF file(s), including split shards; descriptor-derived bounded positional reads; exact-adjacent coalescing for full tensors | Yes: selected tensor/layer/expert ranges read on demand | Reads may be served by OS page cache; no destructive cache control; no O_DIRECT default |
| Host RAM | RAMforge `MemoryBudget` + `WeightStreamingManager` | Accounted resident byte vectors + one bounded reusable staging buffer | Yes: bounded cache, explicit residency states, LRU eviction, logical protection pins, failure cleanup | Logical pins are not CUDA pinned memory; manager requires explicit `close` to release charges; synchronous demand loads only |
| Device VRAM | forgeCORE / forge-staging | Static whole-layer CUDA staging or explicit transfer buffers | **No**: RAMforge does not fabricate device-resident streaming | No live-graph replacement/tensor-buffer override; no per-tensor/expert movement; no SSD-to-VRAM decode pipeline |

Ownership rule: RAMforge owns weight identity, descriptors, read planning,
staging/resident budgets, policy and evidence. forgeCORE owns native model/
context graph lifetime, device placement, graph invalidation and any future
safe weight-binding boundary. Native/llama.cpp owns actual graph tensor buffers
and backend synchronization. RAMforge does not call llama.cpp/ggml FFI directly.

## 3. Implemented vertical slice (RAMforge-only)

New module: `crates/ramforge-runtime/src/weight_streaming.rs`.

### Weight units and read planning

- `WeightUnitId` identifies:
  - `tensor:<name>` — one full GGUF tensor;
  - `layer:<N>` — all `blk.N.*` tensors in a layer;
  - `expert:<LAYER>:<EXPERT>` — all routed expert tensors for one layer and
    expert id.
- `resolve_weight_unit` derives segments from GGUF metadata/descriptors without
  reading payload bytes. Expert units require `expert_count` metadata, validate
  the routing tensor naming (`*_exps` / `.expert`), verify the outermost GGUF
  dimension matches `expert_count`, and slice each tensor into contiguous
  per-expert ranges.
- Read planning reuses the same bounded coalescing rules as legacy layer
  streaming (`MAX_COALESCED_GAP_BYTES = 4 KiB`,
  `MAX_COALESCED_SPAN_BYTES = 64 MiB`): full tensors with adjacent/small-gap
  ranges are grouped into one physical read; partial expert slices are read
  individually.
- `GgufDataSource::read_tensor_range_into` was added to read a tensor slice into
  a caller-owned reusable buffer while preserving logical/physical profiling.

### Residency manager

`WeightStreamingManager` is a real bounded SSD-to-RAM cache:

- Explicit states: `StorageBacked`, `LoadingHost` (transient), `HostResident`.
  No device state is exposed because no live device path exists.
- Every resident segment and the single reusable staging buffer are charged to
  the caller's `MemoryBudget` before allocation/read; charges are released only
  after resident buffers are dropped. `close` releases all entries and staging
  charges and is idempotent.
- On a miss the manager:
  1. resolves the unit and validates capacity/staging bounds before mutation;
  2. pre-checks reclaimable capacity and budget before evicting anything;
  3. evicts least-recently-used **unprotected** entries as needed;
  4. allocates/charges the reusable staging buffer latch and destination
     storage;
  5. reads through the reusable staging buffer and copies into exact resident
     segments;
  6. inserts the entry atomically and updates counters.
- On any read/allocation failure, partially loaded data is dropped and all
  unit charges are released; existing cache entries remain consistent.
- `pin`/`unpin` provide logical eviction protection (not CUDA pinned memory).
- Reports and snapshots expose hits, misses, loads, failures, evictions,
  logical/physical bytes read, coalesced ranges, staged/copied bytes, staging
  reuse, current/peak resident entries/bytes and per-unit residency.

### CLI validation surface

`ramforge io weights MODEL --ram ... --cache ... --staging ... --requests ...`
opens a real GGUF model set, executes demand loads/evictions through the manager
and reports JSON or human output. It claims only storage-to-RAM primitive
activity and lists the three tier boundaries in the JSON report.

## 4. Validation evidence

Raw JSON evidence is in [`results/`](results/). All runs used the real local
models without downloads.

### Unit tests

- `weight_streaming` tests: 7 passed, covering tier boundary truthfulness,
  unit-id text parsing, real coalesced layer reads with byte-exact verification,
  cache hits without rereads, LRU eviction with protected entries, budget
  return-to-zero, expert slicing byte-exact verification and staging reuse,
  oversized-unit/staging-too-small/insufficient-budget rejection without cache
  mutation, and read-failure charge cleanup on a truncated file.
- `ramforge-core` adds a reusable tensor-range read test covering exact bytes,
  buffer reuse and profiling counters.

### Real small-model runs

**Qwen2.5-1.5B Instruct Q4_0** (`qwen1_5b_layers_cache.json`):
`--ram 512MiB --cache 128MiB --staging 64MiB --requests
layer:0,layer:1,layer:0,layer:2`

- Each layer: 12 segments, 26,341,376 bytes, coalesced into 1 read range.
- 3 loads, 1 hit, 0 evictions, 79,024,128 bytes read; staging allocated once
  and reused on the next two loads; peak budget 146,132,992 bytes; budget after
  close 0.

**Qwen2.5-1.5B eviction run** (`qwen1_5b_layers_eviction.json`):
`--ram 128MiB --cache 32MiB --staging 64MiB --requests layer:0,layer:1,layer:0`

- Cache holds one 25.12 MiB layer at a time: requests 0 and 1 load, request 0
  again reloads after layer 1 evicted it; 3 loads, 2 evictions, 79,024,128 bytes
  read, budget after close 0.

**DeepSeek-Coder-V2-Lite-Instruct Q4_K_M MoE**
(`deepseek_v2_lite_experts.json`, `deepseek_v2_lite_moe_inspect.json`):

- `deepseek2`, 64 experts, 6 used, 27 layers, routed expert bytes 9,527,361,536,
  per-expert layer-1 size 6,307,840 bytes.
- `--ram 256MiB --cache 8MiB --staging 4MiB --requests
  expert:1:0,expert:1:1,expert:1:0`: each expert is 3 segments/3 ranges totaling
  6,307,840 bytes (down/gate/up slices); 3 loads, 2 evictions because 8 MiB
  cannot hold two experts; 18,923,520 bytes read; staging reused twice; budget
  after close 0.

**Qwen3.8-177B-Flash-Next-Uncensored IQ2_M** (inspection plus real expert
slice reads; **not executed**):

- Model set: 2 shards, 80,086,292,992 bytes (74.6 GiB), 1,224 tensors,
  48 layers, embedding 2,560, `qwen4exp`, 512 experts / 10 used, context
  262,144, file type 29, payload 80,075,269,120 bytes, routed expert bytes
  48,444,211,200, shared expert bytes 95,109,120, uniform 1,971,200 bytes per
  expert/layer. Both legacy and ForgeCore execution are unsupported; inspect
  profile reports mostly IQ2_M with `IQ2_S`/`IQ3_S`/`IQ4_NL` present.
- `--ram 128MiB --cache 16MiB --staging 4MiB --requests
  expert:0:0,expert:47:0,expert:47:1,expert:0:0`: real reads from both shards
  (layer 0 virtual offsets ~29.5–30.3 GB; layer 47 offsets ~79.0–79.8 GB);
  3 loads, 1 hit, no evictions, 5,913,600 bytes loaded; each expert has
  3 segments: down 921,600 bytes, gate 524,800 bytes, up 524,800 bytes; staging
  reused twice; peak budget 10,107,904 bytes; budget after close 0.
- This demonstrates real GGUF expert-layout slicing and split-shard reads, not
  model execution, routing quality or MoE acceleration.

## 5. Working features vs limitations

**Working in R11.0**

- Real bounded demand loads of tensor, layer and MoE expert units from single or
  split GGUF storage into `MemoryBudget`-accounted RAM.
- Explicit storage-backed/host-resident state, LRU eviction, logical pins,
  reusable staging buffer, coalesced full-tensor reads, expert slice reads,
  deterministic reports and cleanup on errors/close.
- Real-model validation across dense Qwen2.5, DeepSeek MoE and the local 177B
  `qwen4exp` MoE layout without claiming unsupported execution.

**Not implemented / not claimed**

- No ForgeCore live weight streaming, no live-graph tensor/layer/expert
  replacement, no controlled SSD-to-VRAM pipeline, no decode transfer/compute
  overlap claim.
- Manager is synchronous and single-threaded; no async read jobs, cancellation
  tokens, read prioritization or predictive prefetch yet.
- Does not replace or modify the validated legacy layer-streaming execution path
  and does not execute MoE routing/compute.
- Logical pins are cache retention protection, not pinned host memory.
- OS page cache is not controlled; logical bytes read may be served from cache.
- 177B `qwen4exp` remains inspect/plan/primitive-only; native execution and
  quality are blocked.

## 6. Recommended next mission

**R11.1 — forgeCORE controlled weight ownership contract implementation** (in
forgeCORE, with a small RAMforge conformance harness): implement the first
minimal safe boundary from the integration contract — caller-owned/accounted
selected-tensor buffers or an explicit pre-layer weight binding hook with
quiescence, completion/error/rollback and observable residency — for static
selected layers/tensors first, then evaluate the MoE expert hook. Without this
forgeCORE/native contract, additional RAMforge-side streaming orchestration
would only widen an untestable interface and must not be reported as controlled
ForgeCore streaming.
