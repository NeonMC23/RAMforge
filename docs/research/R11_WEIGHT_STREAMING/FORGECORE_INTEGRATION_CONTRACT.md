# forgeCORE integration contract for controlled weight streaming

Status: proposal / blocker specification for R11.x. No forgeCORE or native code
was modified for R11.0.

Baseline inspected:

- RAMforge depends on forgeCORE crate rev `631cbae` (local forgeCORE checkout
  was `776ac56`, docs-only ahead at audit time), native pin
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Current forgeCORE exposes static model placement, mmap/no-prefetch load,
  tensor mappings (read-only), page sampling/release/prefetch hints, whole-layer
  CUDA staging (`stage_layer_cuda`, pending/commit lifecycle, standby/pool),
  tensor storage/read helpers, memory breakdown (buffer allocations, not
  physical residency), context state export/import, and forge-staging explicit
  host/device transfer primitives (`submit`, `wait`, `query`, `cancel`,
  `read_fd`, pinned/device buffers).
- Missing: graph tensor buffer override, selected tensor/layer loading for a
  live graph, execution-boundary hook consuming caller-owned weights, dynamic
  layer/tensor/expert replacement, physical residency readback, native abort
  contract for CUDA, and a general transfer/compute overlap/fence contract.

## Ownership split

| Responsibility | RAMforge | forgeCORE | native (llama.cpp/ggml) |
|---|---|---|---|
| Weight identity, GGUF ranges, unit/read plans | Owns | May expose tensor metadata | Owns final graph tensor layout |
| Storage reads and host staging budget | Owns (`WeightStreamingManager`) | May use staging primitives | Backend consumes destination buffers |
| Policy (admission/eviction/pins/prefetch) | Owns | Enforces supported operations only | N/A |
| Live graph synchronization/quiescence | Requests/waits through contract | Owns safe boundary and rejection | Owns backend stream/fence and graph rebuild |
| Weight buffer consumed by compute graph | Supplies bounded buffer/descriptor | Owns binding lifetime and validation | Owns tensor pointers and backend copies |
| Residency/transfer observation | Records RAMforge-managed state | Reports native completion/errors | Reports actual backend facts where exposed |

Invariant: RAMforge must never bypass forgeCORE with direct llama.cpp/ggml FFI.
If forgeCORE cannot perform a requested transition safely, it must return a
typed unsupported/rejected result; RAMforge must report static placement or
unsupported rather than fake success.

## Required contracts

Each contract names the owner, required behavior, failure semantics, and the
acceptance check RAMforge will use. `Status` is against the current pin.

### C1 — Live graph tensor buffer ownership / replacement

- **Owner:** forgeCORE + native.
- **Requirement:** A safe API to bind a graph tensor (or complete layer weight
  set) to a caller-provided/accounted buffer with exact tensor identity, shape,
  GGML type and byte layout validation, or an equivalent native mechanism to
  replace tensor data for a future graph build. Replacement only at a declared
  quiescent boundary; no mutation of an in-flight graph.
- **Failure semantics:** typed mismatch/unsupported/busy errors before mutation;
  original graph/weights remain usable on failure; rollback for partial binds.
- **Acceptance:** RAMforge loads a unit with `WeightStreamingManager`, binds it
  for one layer/tensor, executes a token/decode step through forgeCORE, and
  verifies output equality against a resident baseline plus before/after data
  and lifetime checks.
- **Current status:** missing (no tensor buffer override or live weight
  replacement API; staging is whole-layer CUDA static placement only).

### C2 — Execution-boundary hook / demand callback

- **Owner:** forgeCORE + native.
- **Requirement:** A deterministic boundary before a layer/tensor/expert is used
  where the caller can `ensure_resident`, validate availability, and let
  forgeCORE await/copy/consume the staged data. Hook must define ordering with
  graph build, KV operations, cancellation and context teardown.
- **Failure semantics:** a failed/cancelled load aborts the operation cleanly at
  the boundary; no silent fallback to unmapped/stale weights; no deadlock with
  the compute thread.
- **Acceptance:** real inference trace shows separated prepare/wait/consume
  phases and explicit error propagation for injected read failure/cancel.
- **Current status:** missing (no per-layer compute/transfer hook; staging
  commit requires graph invalidation/quiescence outside compute).

### C3 — Bounded staged weight window (host/device)

- **Owner:** forgeCORE / forge-staging.
- **Requirement:** Caller-bounded host pinned/pageable staging and device buffer
  pool with explicit capacity, allocation/release and reuse semantics, plus
  transfer submit/wait/query/cancel and completion identity. RAMforge must be
  able to charge the same bytes in `MemoryBudget` without double accounting.
- **Failure semantics:** capacity exceeded, allocation failure, transfer failure
  and cancel return typed errors; buffers are returned/released exactly once.
- **Acceptance:** fault-injection loop with repeated load/transfer/evict cycles
  proves peak bytes within limit, zero leaked charges, and cancel completion.
- **Current status:** partial (`forge-staging` primitives and whole-layer
  staging pool/standby exist; no general live weight-window integration or
  completion identity exposed through decode).

### C4 — Selected tensor/layer loading for an existing model/context

- **Owner:** forgeCORE + native.
- **Requirement:** Load/retain only selected tensors or layers on host/device
  rather than requiring all model weights mapped/placed at load time, with
  explicit handle/invalidations for eviction and re-load.
- **Failure semantics:** unsupported architecture/layout rejected up front;
  eviction refuses active/pending tensors; re-load verifies identity/layout.
- **Acceptance:** model larger than resident budget executes at least a bounded
  layer sequence with selected tensors proven not resident before load.
- **Current status:** missing for live graphs (static model load placement and
  whole-layer staged copies exist; model mappings remain the backing source).

### C5 — MoE expert routing-to-load boundary and expert movement

- **Owner:** forgeCORE + native.
- **Requirement:** Before the expert GEMV/FFN for a layer consumes selected
  experts, expose the required `(layer, expert)` set from the native router and
  a safe boundary to ensure those experts' tensors are present; expert tensor
  slices must match the GGUF outermost-expert layout used by RAMforge (and any
  architecture-specific non-uniform layouts must be reported, not assumed).
  First milestone may be static per-tensor CPU/GPU placement overrides; dynamic
  expert load/unload/prefetch requires native support.
- **Failure semantics:** missing/invalid expert mapping rejects the step; no
  silent substitution or stale expert data; cancellation at boundary is safe.
- **Acceptance:** real MoE decode (DeepSeek-Coder-V2-Lite first; 177B only after
  architecture/quantization gates) with routing trace -> RAMforge loads exact
  selected expert units -> output parity against static resident baseline,
  bounded expert residency and measured load counts.
- **Current status:** missing for movement (read-only CPU `ffn_moe_topk`
  observation exists; no expert movement or tensor override API; 177B
  `qwen4exp` execution blocked).

### C6 — Completion, cancellation and failure rollback

- **Owner:** forgeCORE + native.
- **Requirement:** Every async transfer/load returns an identity and observable
  completion; cancellation and errors are safe at boundary/iteration scope,
  with deterministic cleanup and no use-after-release. CUDA abort must not be
  implied by CPU-only abort.
- **Failure semantics:** in-flight work is joined/cancelled before buffer reuse;
  partial graph/weight changes roll back or force a clean rebuild.
- **Acceptance:** injected read/transfer failure, cancel during pending layer,
  context unload during pending work, and repeated open/close all leave zero
  pending operations and pass output/error assertions.
- **Current status:** partial (`forge-staging` wait/query/cancel primitives;
  no CUDA abort in native, no execution-level pending/rollback contract).

### C7 — Physical residency and transfer observation

- **Owner:** forgeCORE + native.
- **Requirement:** Distinguish allocated buffers from physically resident bytes
  and report per-weight/unit residency/transfer completion without claiming
  residency from allocation alone. Expose whether a staged tensor is actually
  bound to the live graph and which generation/context.
- **Failure semantics:** unknown/unavailable observations are reported as
  unknown, never zero or guaranteed.
- **Acceptance:** before/after observation correlates with actual selected
  loads/transfers and catches stale/invalid handles.
- **Current status:** partial/missing (mapping mincore sampling and buffer
  allocation breakdown exist; no live graph weight residency or guaranteed
  transfer residency getter).

### C8 — Static MoE placement via tensor overrides

- **Owner:** forgeCORE + native.
- **Requirement:** Expose static per-tensor/per-layer CPU/GPU placement overrides
  (already meaningful in common llama.cpp CLI) through forgeCORE model/context
  options, with validation and reproducible device assignment observation.
- **Failure semantics:** unsupported architecture/backend rejects explicitly;
  partial placement reports effective assignment.
- **Acceptance:** real MoE model loads with selected experts/layers on CPU/device
  and reports effective placement; no claim of dynamic paging.
- **Current status:** missing (forgeCORE does not expose tensor override options).

### C9 — Overlap evidence contract

- **Owner:** forgeCORE + native.
- **Requirement:** If future work claims read/transfer/compute overlap, expose
  distinct phase timestamps, stream/fence identity, wait points and completion
  ordering so RAMforge can measure real overlap rather than infer it from async
  submission.
- **Failure semantics:** absence of timing/fence evidence marks overlap
  unvalidated.
- **Acceptance:** real model decode trace demonstrates intersecting transfer and
  compute intervals with bounded buffers and output parity.
- **Current status:** missing (whole-layer staging has one in-flight transfer;
  no general overlap contract; legacy CPU overlap is separate).

## Minimum safe implementation order

1. **C1 + C4 (static, small scope):** bind selected tensor/layer weights from a
   validated RAMforge staging buffer into a graph at a quiescent build boundary,
   with strict layout validation, failure rollback and clean release. This
   immediately tests the ownership/lifetime contract without dynamic scheduling.
2. **C2 + C6 + C7:** add the before-use boundary, completion/cancel/error
   semantics and truthful residency observation for repeated layer streaming.
3. **C8 first, then C5:** static MoE tensor overrides give early value and
   validate expert layout/handles before dynamic expert load/unload.
4. **C3/C9:** add bounded staged windows and overlap/fence evidence only after
   the basic boundary is proven; never claim SSD-to-VRAM streaming before real
   controlled transfer+consume evidence exists.
