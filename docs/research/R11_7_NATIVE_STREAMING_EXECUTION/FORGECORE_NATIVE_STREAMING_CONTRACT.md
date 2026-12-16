# forgeCORE native streaming integration contract (R11.7 audit)

Status: provider-neutral RAMforge contract for missing public forgeCORE
capabilities. Pinned revision: `113d30febbec9542a14460d1033fd71aaea13908`.
No forgeCORE/native/llama.cpp/ggml code was modified by R11.7.

## 1. What forgeCORE already permits safely (and R11.7 consumes)

- Model load/options, metadata, storage facts, bounded tensor copy-out.
- Context open, batch decode, logits, synchronize, memory clear and sequence
  surgery.
- Native KV state serialization: `Context::{seq_state_size,
  export_seq_state, import_seq_state}` (R11.6).
- Actual pre-layer routed-expert demand callback:
  `Context::set_expert_demand_handler` after native top-k completes and before
  `MUL_MAT_ID`.
- Static routed-host-slice binding: `Context::{bind_expert_slices,
  unbind_expert_slices, unbind_all_experts, expert_bindings}`; copies selected
  routed slices into native host slabs and increments consume counters on CPU
  `MUL_MAT_ID`. CPU-only; no device/repacked binding.
- Read-only expert/routing diagnostics and lifecycle/events.
- Between-operation mapping page release/prefetch/sampling hints.

R11.7 wires the demand callback into `InferenceService::generate` with the R11.3
async runtime and R11.6 KV state cache sharing one `SharedMemoryBudget`. Static
bindings prove native consumption for explicitly selected slices; unbound live
demand falls back to native model storage.

## 2. Missing contract A — callback-scoped dynamic expert binding

Needed to make native `MUL_MAT_ID` consume RAMforge-streamed bytes for every
actual routed layer demand instead of only pre-bound static slices.

Required operation (names illustrative; semantics mandatory):

```text
during Context::decode, inside ExpertDemandHandler::on_expert_demand(request):
    bind_actual_demand_experts(
        expected_binding_generation,
        &[ExpertSlice] matching the callback's unique_experts,
    ) -> ExpertBindOutcome
```

or a safe per-layer boundary callback/return value carrying validated slices to
native code.

Required semantics:

1. **Authorization scope:** permitted only from the active demand callback for
   the sole in-flight native context/decode. Replaced configurations return
   typed `Busy`/`StaleGeneration` errors without changing bindings.
2. **Validate-before-mutate:** validate model/layer/tensor identity, routed
   layout (`ne/nb`, dtype, stride, host/CPU-only, unrepacked), expert range,
   exact slice byte size, no duplicates and uniqueness vs callback demand
   **before** any state mutation; failure aborts decode with original bindings
   intact.
3. **Lifetime:** native copies (or explicitly borrows with a documented fence)
   bytes only for the callback's layer window. If native copies into model-owned
   slabs, RAMforge cache buffers may be released after callback return; if
   native borrows caller pointers, native must guarantee no use after
   `on_expert_release(Completed|Cancelled)` and return an explicit completion
   signal before RAMforge releases pins/cache entries.
4. **Release/rollback:** at layer end (`Completed`) or abort/cancel/panic,
   bindings installed for that demand are released or restored atomically;
   no stale pointer survives into the next decode/context/model generation.
5. **Consumption proof:** expose per-binding/per-callback consume counts or
   bytes actually read so RAMforge can prove streamed slices were consumed.
6. **Cancellation:** native abort from within/after callback must call
   `Cancelled` release, reset graph/scheduler safely and leave no active window.
7. **Boundary limits:** explicit rejection for GPU/repacked/unsupported
   architectures; no silent fallback that claims consumption.
8. **Fallback:** if binding is not performed or fails semantically, native must
   either run model storage with truthful "unbound" report or abort — never
   substitute stale data silently.

Acceptance: real DeepSeek-Coder-V2-Lite decode where per-layer actual-demand
slices are loaded asynchronously by RAMforge, bound dynamically, consumed
(`consume_count`/consume bytes per layer>0), and output matches baseline;
injected failure/cancel leaves zero active bindings/windows/leaked budget;
stale/busy/duplicate/mismatched layouts reject atomically.

## 3. Missing contract B — dense layer/tensor host-buffer handoff

Needed for R11.0/R11.3 dense weight streaming to participate in real native
compute.

Required operation (illustrative):

```text
LayerBufferBoundary:
  prepare(window_id, layer, &[TensorSlice { name, dtype, shape, byte_layout,
                                            buffer: caller-owned bytes/descriptor }])
  validate -> Ready | TypedError
  consume at layer boundary (native graph bound to buffer, quiescent/rebuild rules)
  complete(window_id, Consumed | Cancelled | Failed) -> release/borrow signal
```

Required semantics:

1. **Identity/layout validation:** exact model tensor name, shape, GGML dtype,
   stride/quant block layout, size and layer membership; reject before graph
   mutation.
2. **Ownership/lifetime:** either native copies into model-owned storage with
   explicit peak accounting, or explicitly borrows caller storage under a
   documented execution fence; RAMforge owns the host budget and releases buffers
   only after `complete/Consumed|Cancelled|Failed`. No raw pointer escapes to
   RAMforge.
3. **Synchronization:** substitution/rebinding only at declared quiescent
   layer boundaries; graph rebuild/invalidation counters/observation exposed.
   No in-flight graph mutation.
4. **Cancellation/rollback:** failed/cancelled layer preparation aborts cleanly
   with previous graph/model state usable or a typed rebuild-required result;
   no use-after-free or partial tensor mix.
5. **Observation:** truthful effective buffer source (model mapping vs
   caller-provided buffer), consumed bytes and per-layer consumption counters;
   no claim from allocation alone.
6. **No-device fallback:** GPU/device paths require separate explicit device
   buffer/transfer contract; CPU host first.
7. **Provider-neutral RAMforge side:** RAMforge already has bounded read plans,
   staging buffers, residency states and shared budget; it can supply
   validated descriptors and task states once the native operation exists.

Acceptance: a model larger than host budget executes selected dense layers with
streamed buffers, output matches baseline, bounded peak budget, fail/cancel
rollback and no leaked buffers; warm/cold storage observations separated.

## 4. Missing contract C — external paged KV attention

Needed to connect R11.5 host paged KV blocks to native attention.

Required operation:

1. Native attention boundary accepting external K/V block table descriptors and
   physical host buffers in the RAMforge layout (or explicit validated copy).
2. Sequence id/token position/block size/layer/kv head/head dim/format
   validation and generation handles.
3. Shared immutable prefix blocks and copy-on-write semantics; native must not
   mutate shared blocks in place.
4. Lifetime: RAMforge pins slots until native consume/append completion; no
   eviction/reuse while active.
5. Cancellation/shutdown with clean unwind; truthful live residency/placement.
6. Device KV tier needs separate device buffers, transfer submit/wait/cancel and
   fence/phase evidence (future).

Acceptance: real attention output parity vs contiguous baseline, prefix
sharing/COW correctness, cancel/failure zero residue; until available, R11.5
remains host management and R11.6 snapshots remain contiguous native KV state.

## 5. Provider-neutral RAMforge-side preparation status

- Existing RAMforge components already provide: explicit weight-unit/read-plan
  descriptors, bounded host staging, async priorities/dedup/cancellation,
  expert demand descriptors and cache readiness, paged KV block tables/COW/
  retention, native KV snapshot state, shared-budget accounting/eviction
  safety.
- R11.7 adds the missing **execution lifecycle wiring** possible with current
  APIs: async demand callback inside real native decode, static consumption
  proof, shared budget with native KV cache, cancellation/failure cleanup and
  real evidence.
- R11.7 does **not** add a new fake bridge for dense buffers or dynamic expert
  binding; those wait on the contracts above.

## 6. Integration order

1. Contract A (callback-scoped expert binding): highest near-term value for MoE
   streamed execution and directly builds on R11.4/R11.7.
2. Contract B (dense layer buffer handoff): unlocks R11.0/R11.3 dense streaming.
3. Contract C (paged KV attention): unlocks R11.5 native paged KV and future
   multi-sequence/long-context memory management.
4. Device transfer/overlap contracts only after host CPU paths are validated.
