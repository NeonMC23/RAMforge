# forgeCORE integration contract — MoE expert streaming and prefetch

Status: R11.2 proposal/blocker specification (historical). **Implementation
update 2026-12-16:** R11.4 implements E1/E2/E3/E4/E5 for CPU host-static
placement and actual-demand windows, with real DeepSeek validation; E6 (VRAM
expert tier/device transfer) remains unsupported and no GPU or overlap claim is
made. See [`../R11_4_EXPERT_BOUNDARY/README.md`](../R11_4_EXPERT_BOUNDARY/README.md)
and forgeCORE `docs/EXPERT_BOUNDARY.md`.

Originally no forgeCORE or native code was modified by the R11.2 mission.

Inspected baseline: RAMforge pins forge-core rev `631cbae`; the local forgeCORE
checkout (`f39b4bc` at inspection time) differs from that pin only by
documentation/roadmap commits. Existing relevant capability is read-only CPU
`ExpertRoutingObservation` from `ffn_moe_topk`; there is no expert movement,
pre-layer routing/streaming hook, graph buffer substitution, or physical
residency guarantee.

## What RAMforge already provides

- Stable `ExpertId { model, layer, expert }` and GGUF-derived `ExpertCatalog`.
- Exact descriptor/scan-derived expert slices through R11.0
  `WeightUnitId::Expert`; split shards and chunk reads are implemented.
- Bounded host-RAM cache, logical active-window pins, LRU eviction, reusable
  staging, shared `SharedMemoryBudget`, pressure, failure/cancel rollback and
  useful/wasted prefetch accounting.
- Routing-to-streaming boundary:
  - `ExpertDemand { layer, experts, provenance, source }`
  - `begin_expert_window(source, budget, demand) -> ExpertWindowToken`
  - `complete_expert_window(token)`
  - `cancel_expert_window(budget, token)`
  - `ExpertDemand::from_routing_observation(&ExpertRoutingObservation)` accepts
    only complete, valid single-token observations.

RAMforge cannot bind these cached expert slices into a live graph. The
remaining contract is native/forgeCORE work.

## Required contracts

### E1 — Expert-granular weight binding / buffer override

- **Owner:** forgeCORE + native.
- **Requirement:** Bind a validated set of expert tensor slices (gate/up/down
  for a `(layer, expert)` set, plus shared experts) into the graph's
  `MUL_MAT_ID` weight consumption, or provide a caller-owned bounded buffer
  whose expert layout is validated against GGUF descriptor metadata
  (tensor identity, dtype, shape, stride, expected byte ranges). Start with
  static pre-load placement for selected experts/layers (CPU and device where
  supported) before dynamic replacement.
- **Required semantics:** reject mismatched shape/type/layout; no partial bind;
  original graph/buffers remain valid on failure; explicit release and generation
  invalidation. No direct pointer substitution from RAMforge.
- **Acceptance test:** load selected DeepSeek-Coder-V2-Lite expert slices via
  `ExpertCacheManager`, bind them into a forgeCORE context, run one token, and
  compare output/logits against an all-resident static baseline; verify
  before/after binding metadata and clean unload.
- **Current status:** missing. Native `MUL_MAT_ID` reads the full expert tensor
  and indexes rows; there is no per-expert tensor override in forgeCORE.

### E2 — Pre-layer routing-to-streaming callback

- **Owner:** forgeCORE + native.
- **Requirement:** At a safe boundary before layer L's MoE computation, pass
  the exact selected `(layer, expert)` set to a registered callback (or fetch a
  completion handle) that can demand-load/pin experts via RAMforge's boundary,
  then wait for readiness before compute. Must define ordering with graph build,
  KV operations, cancellation and context teardown.
- **Important timing constraint:** the pinned graph computes router top-k
  immediately before `MUL_MAT_ID`; there is no within-layer lead time. A
  useful live lookahead/prefetch requires either (a) splitting decode at a
  layer boundary so RAMforge can serve the next layer's experts while the
  previous layer computes, or (b) a native precomputed/speculative routing hint
  contract with explicit miss handling. Do not claim prefetch benefit without
  lead-time evidence.
- **Failure semantics:** callback failure/cancel aborts the step cleanly at the
  boundary; no stale/missing expert reads; no deadlock.
- **Acceptance test:** real DeepSeek decode calls the RAMforge boundary for a
  layer, loads selected experts from storage, and releases pins on completion
  or cancellation; injected read failure/cancel leaves context usable or cleanly
  failed.
- **Current status:** missing. Routing observation is read-only and arrives
  after top-k on CPU; no callback pauses/rebinds the graph at a layer boundary.

### E3 — Expert residency/pin lifetime and static placement controls

- **Owner:** forgeCORE + native.
- **Requirement:** expose static per-tensor/per-expert CPU/device placement or
  override configuration so RAMforge can host selected hot experts and keep
  others off device, and expose which device each tensor/expert was statically
  assigned to. For dynamic windows, native must honor active expert pins until
  compute completion and reject eviction/release of in-use experts.
- **Failure semantics:** unsupported architecture/backend/placement rejects
  explicitly with effective-assignment report; no silent fallback.
- **Acceptance test:** a real MoE model loads with selected experts host-resident
  and/or device-resident according to explicit overrides; effective placement
  matches requested assignment; no dynamic movement claim.
- **Current status:** missing. forgeCORE does not expose tensor buffer override
  options; whole-layer CUDA staging is static and layer-granular.

### E4 — Completion, cancellation, rollback and concurrency for expert moves

- **Owner:** forgeCORE + native (building on forge-staging primitives).
- **Requirement:** every asynchronous read/transfer/bind for an expert window
  has an identity, completion/wait, query, cancel and error propagation.
  Multiple request windows must not corrupt each other's pin/lifetime state.
  Rollback on partial failure must restore a valid graph/context or force a
  cleanly rebuildable state.
- **Acceptance test:** concurrent window requests + injected failure/cancel +
  teardown during pending work all terminate without deadlock, stale bindings or
  leaked buffers/charges; RAMforge budget after close is zero.
- **Current status:** partial primitives only (forge-staging submit/wait/query/
  cancel; no live execution-level expert contract or CUDA abort).

### E5 — Truthful expert/weight residency and transfer observation

- **Owner:** forgeCORE + native.
- **Requirement:** report which expert/tensor slices are actually present and
  bound for the live context generation, separate from allocated capacity,
  mmap size or OS page-cache hints. Report transfer completion and whether a
  copy/consume finished; unknown values must be unknown, not assumed resident.
- **Acceptance test:** observations correlate with selected expert loads and
  catch stale handles/generations; no claim of physical VRAM residency without
  backend evidence.
- **Current status:** missing for live expert/weight bindings; mapping page
  sampling and buffer allocation breakdown are not equivalent.

### E6 — VRAM expert tier and backed transfer (longer-term)

- **Owner:** forgeCORE + native; hardware validation required.
- **Requirement:** only after E1–E5: bounded device expert buffers and verified
  host→device / device→host expert-slice transfers with explicit wait/fence and
  compute overlap evidence. RAMforge must never claim device residency before
  this exists.
- **Acceptance test:** real MoE decode demonstrates bounded VRAM expert window,
  transfer/cancel/error cleanup and measured overlap/output parity.
- **Current status:** blocked; no fake GPU residency/transfer exists in R11.2.

## Minimum safe implementation order

1. **E1 static + E3 static placement:** prove selected expert slice binding
   against a resident baseline on CPU/GPU where supported; validate layout and
   release semantics.
2. **E2 boundary + E4 completion/cancel/rollback:** connect the already-defined
   RAMforge `ExpertDemand` boundary at a real layer boundary and prove failure
   handling.
3. **E5 observation:** make residency/binding claims verifiable.
4. **Cross-layer prefetch evaluation:** only with real lead time (layer
   boundary or verified scheduling), compare demand-only, recent-reuse,
   frequency and lookahead policies on real traces; track wasted reads and
   output parity.
5. **E6 VRAM tier:** only after hardware/native validation; otherwise keep
   device tiers explicitly unsupported.

## Implementation addendum (2026-12-16, R11.4)

Implemented in the patched pinned native revision + forgeCORE + RAMforge:

- E1: validated static routed-expert slice binding into native-owned aligned
  host slabs with explicit unbind/generation/consume observation.
- E2: native pre-layer callback after `ffn_moe_topk` actual-id readback and
  before MoE weight consumption; RAMforge `ExpertCacheManager` start/complete/
  cancel window integration; clean abort/retry.
- E3: host-only static placement readback/classification; shared tensors
  distinguished; GPU/repacked binding rejected explicitly.
- E4: window identity, completion/cancel/failure cleanup, panic containment,
  user-cancel abort path, zero leaked charges after close, concurrent window
  tests preserved from R11.2/R11.3.
- E5: bound slice placement/consume counters, cache hits/misses/loads/evictions
  and native lifecycle counters; native slab bytes separated from RAMforge
  budget; no VRAM/page-cache residency claim.
- E6: **not implemented**; explicit device/VRAM expert tiers remain unsupported.
- No within-layer routing lead time or prefetch benefit claim was added.
