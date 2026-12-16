# forgeCORE capability and blocker audit for R11.6

Status: audit of RAMforge's pinned forgeCORE revision
`113d30febbec9542a14460d1033fd71aaea13908` (safe `forge-core` API only). No
forgeCORE, native, llama.cpp/ggml, Studio or other repository code was modified.

## 1. Public surface relevant to native execution orchestration

At the pinned revision RAMforge consumes these public `forge-core` surfaces:

| Area | Public API | What it actually enables |
|---|---|---|
| Model load/placement | `Model::{load, load_with_options}`, `ModelOptions` (`GpuLayers`, `SplitMode`, devices, `ModelLoadMode`, `use_extra_bufts`), metadata, `tensor_storage`, `memory_breakdown`, `layer_staging_plan`, `read_tensor_bytes` | Loads the full native model mapping; exposes read-only metadata and bounded copy-out reads |
| Context execution | `Context::{open, decode, logits, synchronize, memory, clear_kv}` via RAMforge adapter, `BatchBuilder`/`Batch`, continuous/multi-sequence batches | Real native CPU/GPU execution |
| KV sequence surgery | `Memory::{clear, remove_range, copy_seq, keep_seq, shift_positions, scale_positions, pos_min, pos_max}` | Native contiguous KV sequence management; no external paged block table |
| Native KV state snapshots | `Context::{state_size, export_state, import_state, seq_state_size, export_seq_state, import_seq_state}`, `State`, `SeqState` | Opaque whole-context or single-sequence serialized KV state copy-out/restore; used by R11.6 |
| Residency/page hints | `Model::{instance_id, lifetime_state, release_mapping_pages, tensor_mappings, release_tensor_pages, prefetch_tensor_pages, sample_tensor_pages}`, `ResidencyError` | Between-operation file-mapping page hints/observations; no caller-supplied dense weight buffers, no intra-decode eviction |
| Expert boundary (R11.4) | `Model::{expert_info, expert_tensors}`, `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts, expert_bindings, set_expert_demand_handler, clear_expert_demand_handler, expert_boundary_events, expert_lifecycle_state}` | Static CPU host-slab binding of routed expert slices; synchronous actual-routing demand/release callbacks; no GPU expert tier |
| CUDA staging (advanced) | `Context` staged-layer/pending/standby/pool APIs and `forge_core::staging` | CUDA-specific layer staging where a matching native CUDA build exists; not a generic dense-weight streaming contract |

The native execution path in RAMforge (`InferenceService`, `ramforge run
--backend forgecore`) uses model load, context open/decode/logits and (optionally)
CUDA staging/residency diagnostics. The R11.0/R11.2/R11.3 host caches are not
supplied to native dense compute; R11.4 static binding and R11.5 paged KV remain
the only host→native expert/KV handoffs and are scoped as documented.

## 2. Why native dense weight streaming (A) is blocked

Missing public capability:

1. No API to replace or bind a dense model tensor/layer to a caller-owned host
   buffer for live graph execution. `Model::read_tensor_bytes` is a bounded
   copy-out, not a buffer handoff; `ModelOptions` and tensor storage are
   load-time facts; `release_tensor_pages`/`prefetch_tensor_pages` are
   OS-mapping hints, not RAMforge-controlled streaming.
2. No public execution-boundary hook before each dense layer/tensor that could
   await a RAMforge load, validate a destination buffer, and swap it into the
   graph safely.
3. No contract for native consumption/lifetime of a caller buffer or for
   rollback if a layer buffer is unavailable.

Consequence: RAMforge can stream GGUF bytes into its own host cache and can
validate bounded reads, but cannot make forgeCORE/libllama's dense forward pass
consume those streamed buffers using the public pinned API.

Required forgeCORE contract (future): a safe layer/tensor boundary with
caller-owned buffer validation, explicit lifetime/consumption completion,
graph quiescence/rebuild rules, typed failure/rollback and truthful residency
observation.

## 3. Why live streamed MoE expert execution (B) is partially connected

What already works (R11.4):

- `Context::set_expert_demand_handler` receives actual post-top-k selected
  expert ids before `MUL_MAT_ID`; RAMforge's `ExpertBoundaryBridge` loads/pins
  selected experts through `ExpertCacheManager` and releases them after the
  layer.
- `Context::bind_expert_slices` can copy selected routed expert slices into
  native host slabs; native `MUL_MAT_ID` consumes bound slices and increments
  consume counters. Static pre-decode placement was validated on real
  DeepSeek-Coder-V2-Lite with exact baseline logits.

What is missing for genuine per-layer streamed expert consumption:

- `ExpertDemandHandler::on_expert_demand(&mut self, &ExpertDemandRequest)`
  provides no safe context/binding handle. The handler cannot call
  `Context::bind_expert_slices` from inside the callback because the context is
  exclusively borrowed by `decode`.
- Native callback-scoped binding is currently exercised through raw `forge-sys`
  in forgeCORE tests; the safe `forge-core` API does not expose an equivalent
  callback handle or return-value binding mechanism.
- Calling `bind_expert_slices` outside the callback requires model/context
  quiescence; native decode executes all MoE layers in one `decode` call, so
  there is no safe RAMforge-controlled per-layer boundary between callbacks.
- Binding selected slices before decode only works for experts known before
  routing (caller-supplied/static or speculative); it cannot cover arbitrary
  actual per-layer routing without prediction and native fallback remains model
  storage.

Consequence: R11.4's live demand windows are real routing/residency observation
and cache activity, but only pre-bound static slices are proven consumed from
RAMforge-loaded bytes. A safe public callback-scoped binding contract (or a
per-layer split-decode boundary) in forgeCORE is required for full dynamic
expert streaming.

Required forgeCORE contract (future): a public callback-scoped expert binding
operation (validating the sole in-flight context and generation) or a safe
layer-boundary API that lets RAMforge provide validated slices for the exact
actual demand and receive consumption/rollback confirmation.

## 4. Why native paged KV integration (D) is blocked

Missing public capability:

1. No native paged KV block table, physical block/slot override, or API to bind
   external host KV buffers to attention.
2. Native KV allocation remains contiguous/context-owned; `Memory` operations
   and `State`/`SeqState` serialization are opaque native representations, not a
   paged block-table interface.
3. No native attention kernel path that reads RAMforge `KvCacheManager` slots
   (`[layer][slot][kv_head][head_dim]`) or accepts RAMforge block descriptors.

Consequence: R11.5's host paged KV manager remains a host memory-management
foundation and is not used by native attention. R11.6 deliberately uses the
supported native sequence-state snapshot API (`seq_state_size`,
`export_seq_state`, `import_seq_state`) rather than pretending to integrate
paged KV. Those snapshots are contiguous serialized native KV cells with
explicit model/context compatibility requirements and budgeted host storage.

Required forgeCORE contract (future): safe external KV buffer/block-table
handoff with format/layout validation, copy-on-write/shared-prefix semantics,
attention-kernel support, cancellation/shutdown and truthful live residency
observation. GPU KV tiers additionally need explicit device buffers and transfer
completion/fence contracts.

## 5. What R11.6 consumes and guarantees

Consumed public forgeCORE APIs through `ForgeCoreSession`:

- `Context::seq_state_size(seq)`
- `Context::export_seq_state(seq) -> SeqState`
- `Context::import_seq_state(seq, &SeqState)`
- `Context::memory().clear(true)` via `clear_kv`
- existing model/context/decode/logits/synchronize and metadata getters for the
  validation benchmark.

Guarantees added by RAMforge:

- Host snapshot bytes are reserved against `SharedMemoryBudget` before native
  export allocates them; commit checks exact serialized size; abort/failure
  releases the reservation exactly once.
- Snapshot entries are immutable and refcounted/pinned while native import uses
  them; eviction/shutdown never drops pinned snapshots and never drops active
  sequence data (snapshot bytes are host-owned copies, not live native KV).
- Compatibility keys are conservative; incompatible models/contexts do not
  restore snapshots.
- Import failure clears the context KV and falls back to full prefill in the
  service path; corrupt snapshots are recorded as restore failures and never
  silently alter output.
- Cleanup is verified by accounting checks and zero residual budget after
  shutdown.

Explicit non-claims:

- No native paged attention, GPU/VRAM KV residency/transfer, dense weight
  streaming or dynamic streamed-expert consumption is implemented by R11.6.
- Snapshot serialization size is not native resident/allocated memory; native
  model/context/KV allocations remain outside RAMforge's `MemoryBudget`.
