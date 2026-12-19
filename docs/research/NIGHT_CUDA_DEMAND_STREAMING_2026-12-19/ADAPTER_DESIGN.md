# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — RAMforge adapter design (blocked on public contract)

**Status:** **IMPLEMENTED** in `crates/ramforge-runtime/src/cuda_dynamic_expert.rs`
and integrated through `InferenceService` over the verified public forgeCORE
contract revision `55166f98327187c45be245c7b734e90555ab2192`
(`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`, patch 0013). This document preserves
the adapter design that preceded publication (when public `52dd15a`/`98dfd56`
lacked the contract) and maps it to the implemented seam. It uses only safe
public `forge-core` APIs, no raw/private CUDA FFI.

## 1. Target dataflow

```text
native CUDA decode
  -> actual top-k selects routed experts for a layer (CPU/GPU graph node)
  -> forgeCORE publishes a synchronous decode-thread CUDA demand callback
       (window id, layer, selected/unique experts, n_tokens, execution gen)
  -> RAMforge DynamicCudaExpertBridge (policy/cache/budget/lifecycle)
       a. resolve requested (tensor, expert) slices and cache/residency window
       b. reserve host staging + device budget BEFORE loading/upload
       c. obtain bytes from existing GgufDataSource/ExpertCacheManager policy
       d. upload/prepare device buffers through the public callback handle
       e. bind every selected (routed tensor, expert) pair for the window
       f. return nonzero window id to forgeCORE
  -> native CUDA MUL_MAT_ID consumes only bound external device pointers
       (native consume_count/copied_bytes + explicit fallback counters)
  -> forgeCORE release/completion callback (Completed / Cancelled)
       g. observe consumption + fallback/coverage evidence
       h. unbind/unregister/release-through-completion; release budget only
          after native destruction/lease drain
       i. close/cancel path drains pending completions with zero residue
```

The essential property is **causality from actual routing demand to external
device preparation inside the same active decode window**. Quiescent-boundary
pre-binding (current `CudaExternalExpertManager`) is a separate supported mode
and must never be labeled callback-scoped dynamic execution.

## 2. Proposed forgeCORE contract seam (requirements, not a committed API)

A future public `forge_core` API should be additive and versioned (for example a
new contract version), with an examiner-friendly split between:

1. **Demand owner/trait** installed on a GPU-offloaded `Context`, analogous to
   `StreamingExpertHandler` but only accepting a GPU model and exposing a
   callback-scoped `CudaExpertExecution` handle. The handle must not escape the
   synchronous callback, must not require borrowing `Context`, and must only be
   valid on the sole decode thread/context/window inside native execution.
2. **Demand/release request records**: execution generation, layer, raw
   selected experts, sorted/dedup unique experts, `n_expert_used`, `n_tokens`,
   opaque window id, and outcome (`Completed`/`Cancelled` with reason).
3. **Callback-scoped device-expert operations**:
   - allocate/pool/import device buffer ownership (or accept a public device
     buffer/view handle minted by `GpuRuntime`), with immutable bytes,
     alignment/layout/dtype validation, same runtime/device checks and
     `direct_pointer_binding_verified`/ownership metadata;
   - upload/prepare bytes from pinned host memory with explicit stream/event
     or targeted completion ordering, safe inside the callback;
   - atomically bind/replace a complete tensor group for the current window or
     staged group, with generation validation and rollback;
   - unbind/unregister/release through an exact completion handle;
   - return bounded observations (`consume_count`, `copied_bytes`,
     `read_count`, placement, ownership, `fallback`/coverage records).
4. **Native diagnostic/counter facts**: external-resource consumption and a
   distinct model-storage fallback/coverage observation (consumed model-owned
   slots/bytes or bound/selected counts) so a partial binding cannot be
   confused with full external execution.
5. **Failure/cancellation/lease semantics**: error/panic in demand rolls back
   callback-created resources and aborts decode; release-after-completion;
   cancellation/interrupt/teardown cleanup; stale generation/reentrancy/
   wrong-context/device/thread rejection without changing prior bindings.

RAMforge must not wrap private `forge_sys` symbols, call CUDA APIs, duplicate
native allocation/transfer/synchronization/lease/completion logic, or inspect
unpublished local forgeCORE worktrees to bridge a missing API.

## 3. RAMforge module/ownership map for the future adapter

The implementation should be a small extension/reuse of existing RAMforge
modules, not a new parallel runtime:

| RAMforge module | Responsibility after contract exists | Reuse / new seam |
|---|---|---|
| `dynamic_expert.rs` | Existing demand/cache window orchestration, bounded evidence schema, failure injection hooks for CPU; policy concepts reusable | Extract shared window/cache/demand bookkeeping helpers only if it reduces duplication; keep CPU path unchanged |
| **new** `cuda_dynamic_expert.rs` (proposed) | `DynamicCudaExpertBridge`, `DynamicCudaExpertHandler`, bounded CUDA-demand stats/window/resource/fallback snapshots, handler installation on GPU context, lifecycle cleanup | Small sibling of `dynamic_expert.rs`; uses public future CUDA callback types only; fallback observation must report unknown/unavailable rather than fabricate zero if native counters absent |
| `cuda_external_experts.rs` | Existing quiescent-boundary `CudaExternalExpertManager` remains unchanged for explicit pre-binding/replacement; provide shared bounded device-budget/admission/owner/quiescence helpers if useful | Preserve current API/behavior and tests; do not silently turn quiescent bind into callback-scoped bind |
| `gpu_runtime.rs` / `device_budget.rs` | Host/device separate budgets; reserve-before-allocate/upload; owner buffer and completion metadata; diagnostics | Existing `DeviceMemoryBudget` and `R12GpuRuntime`; no raw CUDA |
| `inference_service.rs` | Opt-in service configuration (`with_cuda_dynamic_expert_boundary` or equivalent), model/device validation, session install/cleanup, bounded evidence access | Mirror `with_dynamic_expert_boundary`; reject conflicts with classic CPU boundary/incompatible paged-KV mode explicitly |
| `forgecore.rs` | Adapter methods over new public forgeCORE types; preserve existing pin-compatible methods behind versioned dependency | Compile-time safe adapter; no `forge_sys`/FFI |

### 3.1 Cache/residency reuse

- Routing demand uses the actual selected expert set from the CUDA callback,
  not a prediction/pre-bound full table.
- Existing `ExpertCacheManager`/`GgufDataSource`/host staging policy can supply
  cold slices; RAMforge may keep a bounded host staging pool and a bounded
  device slice cache keyed by `(model_id, tensor, expert, generation)`.
- Host staging bytes are charged to `SharedMemoryBudget`; device bytes are
  charged to the separate per-device `DeviceMemoryBudget` **before** native
  allocation or upload. The two ledgers are never merged numerically.
- A cache miss may be loaded from file into host memory and uploaded through
  the public callback handle. A cache hit still revalidates tensor/expert
  metadata, resource generation, alignment, size, dtype and device identity.
- Eviction policy remains RAMforge-owned: only unbound resources with no
  outstanding transfer/consumption/release references may be evicted; budget
  charges remain until native destruction/completion is observed.

### 3.2 Callback/window algorithm (proposed)

```text
on_cuda_demand(req, execution):
  reject if reentrant/invalid thread/session closed/stale execution
  window = bridge.windows.begin(layer, unique_experts, n_tokens, req.generation)
  for each required routed tensor of layer:
    for each selected expert:
      slice = catalog.lookup(tensor, layer, expert)
      charge host staging reservation; obtain bytes via cache/GGUF source
      charge device budget reservation (owner allocation via public handle)
      upload bytes with public callback transfer/order semantics
      wait/query only via the contract's permitted callback-safe completion
      register immutable external device slice (id, generation, identity)
      verify native observation (placement, size, dtype, direct pointer)
      bind window tensor group with generation validation
  if any step fails/panics:
    unbind/unregister/release every window resource; release reservations
    after native completion; abort decode (never silently fall back as success)
  return nonzero window id
```

Failure policy must be deterministic: if the contract allows fallback when a
slice cannot be obtained, expose the native fallback decision explicitly and
report it as fallback evidence, **not** as full external coverage. If the
callback returns an error, decode must abort/rollback per contract; RAMforge
does not mask it with a silent CPU fallback.

### 3.3 Completion, release and cleanup

- Each resource carries `(resource_id, resource_generation)`, current binding
  generation, budget reservation id, owner metadata, host staging metadata,
  and optional `NativeStreamingReleaseCompletion`-equivalent exact handle.
- Unbind and unregister happen in reverse creation order; device budget is
  released only after native destruction/completion says the payload is gone
  and owner views/leases are quiescent. Pending releases are polled/drained on
  release, cancellation, failure and close; timeout leaves a bounded failure
  diagnostic and retains budget charge rather than lying about cleanup.
- Injected/real errors at reserve, allocation, upload/transfer, register,
  bind, decode consumption, release and completion must each be tested for
  rollback/zero residue. Stale generation/reentrancy/wrong-context calls must
  leave previous bindings and budgets unchanged.

## 4. Diagnostics schema (bounded)

Proposed bounded records (mirror existing `DynamicExpertEvidenceSnapshot`
conventions; schema version additive):

- `stats`: requested/succeeded/failed/cancelled windows, uploaded bytes,
  device allocated/committed/pending/released/outstanding bytes, host staging
  bytes, external bind/unbind/unregister/release counts, native
  `consume_count` total, `copied_bytes` total, `fallback` count/bytes (or
  explicit `fallback_observation_available=false`), cache hits/misses,
  evicted/retained resources, last error/layer/window.
- per window: layer, selected/unique experts, n_tokens, execution generation,
  cache/window outcome, uploaded/bound resource summaries, consume/copy
  counters, fallback records if provided, cleanup status/error.
- per resource: id/generation/binding generation, tensor/layer/expert,
  dtype/shape/bytes, placement/ownership/device, direct-pointer verified,
  bound/lease/inflight state, consume/copy counts, release state.
- **No fabricated fallback zero:** if forgeCORE contract lacks fallback
  observations, the field must say unavailable/unknown; RAMforge must not
  claim unbound slots were external or model-owned from inference alone.

## 5. Acceptance tests to run when the contract lands

1. **Contract unit/CPU-interface tests:** handler registration rejected on
   unsupported placement, callback handle cannot escape, reentrancy/stale
   generation/wrong-context rejection, validation rollback.
2. **RTX 3050 F32 `tiny-qwen2moe` real-hardware proof (first):**
   - actual post-top-k CUDA demand count > 0 and each window corresponds to a
     real layer/token selected expert set;
   - native `MUL_MAT_ID` external `consume_count` increases during active
     decode; `copied_bytes` for external slices is zero;
   - baseline GPU vs external-resource decode parity within established
     tolerance; CPU parity reported separately;
   - controlled overwrite of external device slices changes logits, proving
     external data was consumed;
   - full binding gives external fallback count/bytes = 0; intentional partial
     binding (or a documented fallback fixture) yields native fallback count >
     0 matching omitted selected slots — never inferred without native fields;
   - invalid/stale generation/reentrant demand rejected;
   - injected failure at reserve, upload, bind and after-bind rolls back and
     aborts/cleans up;
   - replacement/unbind/release completion drains with zero leaked native
     resources and zero host/device budget.
3. **Regression:** existing R11.8 CPU DeepSeek Q4_K_M callback test and R12.3
   quiescent-boundary CUDA fixture tests remain green; pinned dependency
   contract tests still enforce no raw FFI/path override.
4. **Dtype expansion (only after native support):** repeat hardware parity,
   corruption sensitivity and cleanup for each explicitly supported dtype
   (F16/BF16/quantized) with layout/alignment/architecture restrictions
   documented by forgeCORE. Do not claim quantized CUDA experts before then.
5. **Manual validation:** remains `NOT TESTED` until the user explicitly
   performs and reports it.

## 6. Dependency/pin decision rule

No pin change is proposed in this campaign. A later RAMforge adapter requires:

1. public forgeCORE revision/contract version + API docs + native tests that
   demonstrate the missing guarantees;
2. Hub coordination/handoff review (contract compatibility, migration,
   ownership boundaries, expected evidence);
3. a deliberate RAMforge dependency update separate from any unpublished or
   local forgeCORE worktree, with full CPU/CUDA regression and hardware
   evidence;
4. only after the above, implement the adapter above and make this campaign's
   deferred claims testable.

Until all four hold, RAMforge keeps `52dd15a` unchanged and continues to expose
only the verified quiescent-boundary CUDA manager plus the existing CPU
callback path.


## 7. Implementation mapping (completed after public contract publication)

Public forgeCORE revision `55166f9` provided the proposed seam as:
`GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`,
`GpuExpertUploadReport`, `Context::{set,clear}_gpu_expert_demand_handler`,
`ExpertFallbackObservation`/
`Context::expert_fallback_observation` / handle `fallback_observation`, and
native patch 0013 fallback counters. The implemented RAMforge mapping is:

- **Module:** `crates/ramforge-runtime/src/cuda_dynamic_expert.rs` —
  `CudaDynamicExpertBridge`/`CudaDynamicExpertHandler`, with cached host
  loading via `ExpertCacheManager` + `SharedMemoryBudget` and separate device
  reservations via `DeviceMemoryBudget`. `allocate_device_buffer` /
  `upload_host_bytes` / `register_expert_buffer` / `bind_expert_group` /
  `unbind_expert_buffer` / `release_expert_buffer_with_completion` are issued
  exclusively through the callback-scoped public handle.
- **Adapter:** `forgecore.rs` safe methods for handler install/clear and
  fallback observations; `inference_service.rs`
  `with_cuda_dynamic_expert_boundary` + model mismatch/conflict checks +
  session install/evidence.
- **Window algorithm:** actual demand -> cache window loading -> per slice
  device-budget reserve + staging-budget reserve -> callback device allocate/
  upload report verify -> register observation verify -> commit device budget
  -> atomic tensor-group bind with generation tracking -> release callback
  resource observation verification (consume_count > 0 and copied_bytes == 0
  on completed bound resources) -> fallback observation -> explicit
  unbind/release-with-completion -> budget finalize only after owner view
  quiescence/owner release -> cache window complete/cancel.
- **Diagnostics:** bounded `CudaDynamicExpertStats`/window/resource/fallback
  snapshots plus `CudaDynamicExpertEvidenceSnapshot` combining bridge, native
  streaming state/resources and context fallback observation.
- **Hardware evidence:** RTX 3050 F32 `tiny-qwen2moe` direct + service tests
  in `tests/cuda_dynamic_expert_real.rs`; results in
  [`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md).
- **Explicit non-goals preserved:** F32 tiny-fixture scope only; no async
  upload overlap, no performance claim, no quantized/F16/BF16 CUDA claim, no
  hidden global sync from RAMforge; Manual validation NOT TESTED.
