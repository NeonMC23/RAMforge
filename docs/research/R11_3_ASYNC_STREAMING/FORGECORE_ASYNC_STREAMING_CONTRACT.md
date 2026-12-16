# forgeCORE integration contract — asynchronous weight/expert streaming

Status: R11.3 proposal / blocker specification. No forgeCORE or native code was
modified by this mission. RAMforge pins forge-core rev `631cbae`.

## What R11.3 provides on the host side

- `AsyncWeightRuntime`: bounded workers/queue, request ids/states, priorities,
  duplicate in-flight coalescing, cancellation, backpressure, clean shutdown.
- `WeightStreamingManager` reservations/publish/abort integrated with the single
  `MemoryBudget` and resident cache; lock-free positional GGUF reads.
- `ExpertCacheManager::{new_async, submit_expert_async, ensure_expert_async,
  begin_expert_window_async_detailed, complete_expert_window,
  cancel_expert_window, submit_prefetch_async, finish_prefetch_async_detailed,
  prefetch_async, close}`.
- Pinned host windows: a successful async expert load with
  `pin_on_publish=true` increments the cache pin refcount before completion is
  published; the window reference map mirrors it. `ResidentWeightUnit` contains
  exact `WeightSegment` metadata (`tensor_name`, descriptor index, tensor/file
  offsets, byte length) and vector-backed segment bytes with explicit budget
  charge names. The cache can be closed/shutdown deterministically with zero
  leaked charges.

All of this remains host RAM + storage reads. There is no native graph binding,
device transfer, GPU residency or compute overlap claim.

## Required forgeCORE/native contracts

### A1 — Safe host-buffer handoff at a layer boundary

- **Owner:** forgeCORE + native.
- **Requirement:** At a synchronized layer boundary, forgeCORE accepts a
  completed set of tensor slices (or a caller-owned pinned host buffer + segment
  descriptors) from RAMforge's async window and binds/copies exactly those
  tensors into the graph for that layer. Must validate tensor identity, dtype,
  shape, byte ranges and graph generation; must not expose raw pointers to
  RAMforge.
- **Host lifetime:** the cache entry remains pinned until forgeCORE signals
  completion/release; RAMforge unpins only after the native consume completion
  (success, error or cancel). No buffer may be evicted or reused while a native
  consumer owns it.
- **Failure semantics:** layout mismatch, missing buffer, busy graph or partial
  bind returns a typed error before mutating the graph; original state remains
  usable or the context reports a clean rebuild requirement.
- **Acceptance:** real DeepSeek-Coder-V2-Lite token uses async-loaded selected
  expert slices via this handoff and matches a static resident baseline output;
  injected failure/cancel leaves zero leaked pins/charges and a clean context.

### A2 — Layer-boundary scheduling with lead time

- **Owner:** forgeCORE + native.
- **Requirement:** pause/coordinate execution at a layer boundary so RAMforge's
  async runtime can load and pin the next layer/expert window while prior work
  proceeds or before the layer executes. The pinned graph computes top-k
  immediately before `MUL_MAT_ID`; without a boundary, no useful within-layer
  prefetch lead time exists.
- **Completion:** forgeCORE waits for all required request tickets (including
  coalesced completions) and surfaces cancellation/failure at the boundary;
  no deadlock with decode thread or worker pool.
- **Acceptance:** trace/real decode shows demand windows issued through
  `begin_expert_window_async_detailed`/`ExpertDemand` boundary, with clear
  queue/load timing separated from compute; no claim of overlap without real
  fence/phase evidence.

### A3 — Async cancellation and shutdown semantics

- **Owner:** forgeCORE + native + RAMforge coordination.
- **Requirement:** cancellation at a safe boundary must cancel queued work and
  let eligible in-flight loads abort and release reservations; in-flight native
  graph use must be joined before RAMforge shutdown/close returns. Repeated
  shutdown must be idempotent.
- **Failure semantics:** cancellation returns a typed cancelled result, no
  partial frame published; errors propagate to the decode loop; no use after
  release.
- **Acceptance:** fault-injection tests (cancel before/during load, context
  unload with pending window, repeated shutdown) pass with zero pending work and
  output parity for non-cancelled paths.

### A4 — Static selected-expert placement and routing observation

- **Owner:** forgeCORE + native.
- **Requirement:** expose static per-tensor/per-layer CPU/device placement
  overrides (and report effective placement), plus a routed-expert handoff that
  can pass exact selected `(layer, expert)` ids into RAMforge's boundary. The
  pinned read-only CPU `ffn_moe_topk` observation is useful for evidence/trace
  derivation but arrives after routing with no within-layer lead time.
- **Acceptance:** real MoE model loads with selected experts host/device placed
  as requested, effective placement is observable, and routing-derived demand
  windows can drive `ExpertDemand { provenance: NativeRoutingObservation }`
  without silently inventing expert ids.
- **Current status:** missing for placement/dynamic movement; routing
  observation exists read-only CPU-only.

### A5 — Device transfer (VRAM) tier and overlap proof

- **Owner:** forgeCORE/forge-staging + native; longer-term.
- **Requirement:** bounded device buffers for selected tensors/experts, explicit
  host→device/device→host transfer submit/wait/query/cancel with completion
  identity and fence/phase timestamps, and a native consumer that uses the
  transferred buffer at the layer boundary.
- **Acceptance:** real decode with bounded VRAM window, verified output parity,
  before/after transfer/residency observation and measured overlap. Until then
  RAMforge reports host-RAM only and never fabricates device residency.

### A6 — Truthful residency/assignment observation

- **Owner:** forgeCORE + native.
- **Requirement:** report which tensor/expert slices are actually bound for the
  live graph generation, distinct from allocated buffer capacity or OS page
  cache. Unknown values remain unknown.
- **Acceptance:** matching selected loads against live binding and detecting
  stale handles/generations; no residency claim from allocation alone.

## Integration ordering

1. **A1 + A2 (small scope):** static layer-boundary host-buffer handoff for a
   selected expert window, with pin lifetime and rollback. Validate against a
   real DeepSeek decode output baseline.
2. **A3:** cancellation/shutdown and error rollback across the boundary.
3. **A4:** static placement overrides + routing-derived demand conversion.
4. **A5/A6:** VRAM transfer tier and truthful overlap/residency evidence only
   after the host handoff is proven. Do not claim SSD→VRAM streaming or compute
   overlap before measured native evidence exists.
