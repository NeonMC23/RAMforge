# RAMforge → forgeCORE handoff — NIGHT-CUDA-DEMAND-STREAMING-2026-12-19

**Campaign tracking:** https://github.com/NeonMC23/RAMforge/issues/11  
**RAMforge-owned contract handoff:** https://github.com/NeonMC23/RAMforge/issues/10
(Project #6 item `PVTI_lAHOBCifs84BwXpczhS6AXg`, open/Deferred; resolution
comment records the public contract publication and RAMforge adoption)  
**forgeCORE contract issue:** https://github.com/NeonMC23/forgeCORE/issues/3
(completed by public revision `55166f9`; related proposed issue #2).  
**RAMforge final pin / contract revision (updated after verification):** forgeCORE
`55166f98327187c45be245c7b734e90555ab2192` — public `main` published during
the campaign, adding callback-scoped CUDA expert demand and native fallback
observations (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION=1`,
`EXPERT_FALLBACK_CONTRACT_VERSION=1`, native patch 0013, 13 patches/29 files).
The earlier pin `52dd15a949915c27042aa3f603487ee4bf8dffba` and initial audit at
`98dfd56` are preserved in the audit matrix history.  
**Evidence basis:** [`CONTRACT_AUDIT_MATRIX.md`](CONTRACT_AUDIT_MATRIX.md),
[`ADAPTER_DESIGN.md`](ADAPTER_DESIGN.md),
[`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md). Manual
validation is **NOT TESTED**.

## 1. What is needed from forgeCORE before RAMforge can implement active-decode CUDA demand

### 1.1 Demand callback contract (new public, additive, versioned)

- Install/clear a demand handler only on GPU-offloaded model contexts; reject
  CPU/unsupported placement explicitly. Current
  `Context::set_streaming_expert_demand_handler` rejects `gpu_layers > 0`, and
  `Context::gpu_expert_*` has no handler API.
- Callback timing: synchronous on the decode thread, after actual routed top-k
  selection and before native CUDA routed `MUL_MAT_ID`; not a pre-decode static
  group-bind callback and not a host-predicted substitute.
- Request content: opaque window id (if allocated natively), layer, raw
  `selected_experts`, sorted/dedup `unique_experts`, `n_expert_used`,
  `n_tokens`, execution/window generation, and a callback-scoped execution
  handle that cannot escape the callback.
- Release callback: `Completed` or `Cancelled` outcome with layer/window/
  generation; guaranteed invocation for success, error, panic and cancellation
  paths (or documented equivalent).
- Concurrency/authorization: only the sole active/in-flight context on the
  native callback thread; reject nested/reentrant calls, calls outside the
  callback, stale execution/binding generations, wrong context/device/runtime
  and mutation while any other context is in flight, without changing existing
  binding/budget state.

### 1.2 Callback-scoped CUDA device preparation/binding

- Expose a safe public callback handle (no raw `forge_sys`/CUDA FFI in
  RAMforge) to allocate/import/use device expert buffers, upload bytes (or
  accept an already-completed public `GpuRuntime` transfer), register
  immutable external device slices, and atomically bind/replace the complete
  selected tensor group inside the active callback window.
- Make explicit how H2D upload and bind are ordered relative to native CUDA
  execution (stream/event/fence or synchronous callback semantics) without
  hidden global device synchronization. Generic R12.0 `GpuTransfer` currently
  exists, but there is no contract connecting it to active-decode demand
  binding, and `NativeStreamingReleaseCompletion` is a local release tracker,
  not a CUDA demand/window completion token.
- Define ownership/lifetime: bytes, alignment, shape/dtype identity, device
  identity, `direct_pointer_binding_verified`/ownership observations, exact
  `(resource_id, resource_generation)` and binding generation, and whether
  resources are RAMforge-owned `GpuBuffer` views or native-owned buffers.
- Define callback failure/panic rollback: automatic unbind/unregister/release
  of resources created in the failed window; decode abort/error semantics
  without silent CPU fallback.
- Define cancellation during active decode/teardown: release callback or
  equivalent cleanup with no stale tensor→expert pointers and no leaked native
  resources; drain/in-flight completion behavior and bounded timeout/error
  reporting.

### 1.3 Native fallback/coverage counters

- Current R11.8 CPU and R12.3 model-level partial bindings fall back per
  selected `(tensor, expert)` slot to model-owned storage, and contract
  version 1 has **no fallback counter**. `consume_count` proves only bound
  external resources.
- Provide native fallback/coverage observations per decode window or cumulative
  state: consumed model-owned/fallback slots or bytes, selected vs externally
  consumed slots, and explicit unavailable/unsupported states. RAMforge will
  not fabricate a zero fallback count or call partial binding full coverage.
- Clarify behavior of standalone vs model-level APIs, omitted bound slots,
  unsupported layouts/dtypes, and how fallback interacts with abort/cleanup.

### 1.4 Dtype/hardware scope and release-counter revision

- R12.3 hardware proof is F32 `tiny-qwen2moe`/standalone only. Before RAMforge
  exposes F16/BF16/quantized CUDA external experts, publish supported
  dtype/shape/layout/alignment/architecture constraints and physical-hardware
  parity/corruption/consumption/cleanup tests for each dtype. Keep unsupported
  dtypes explicit (RAMforge currently rejects non-F32 before allocation).
- Public `98dfd56` contains `e6ab431` (sync model-level consumption counters
  before native unregister) which is absent from RAMforge's `52dd15a` pin. If
  RAMforge later considers adopting a newer pin, forgeCORE should publish a
  compatibility/validation note. No pin change is requested now.

## 2. RAMforge ownership boundary in any future integration

- **RAMforge owns:** demand/cache/eviction policy, which experts/layers to
  load or retain, host staging budget and per-device VRAM budget admission,
  reservation/release bookkeeping, scheduling/orchestration, fallback policy
  presentation, lifecycle and bounded diagnostics.
- **forgeCORE owns:** native resource identity/registry, generations/leases,
  device allocation/import/views, transfer/stream/event/fence ordering,
  native bind/replace/unbind, consumption/fallback facts, completion/retained
  references, rollback/quarantine/safety integration.
- **Dependency boundary:** RAMforge consumes only safe public `forge-core`
  APIs; no `forge-sys`/llama.cpp/ggml/CUDA FFI, path override, `[patch]`, or
  unpublished local worktree consumption.

## 3. Acceptance evidence required before RAMforge integrates

1. ForgeCORE public contract revision/version and test evidence on physical
   RTX 3050 F32 `tiny-qwen2moe` (and any later dtype scope): real post-top-k
   demand callback occurs inside active decode, native CUDA `MUL_MAT_ID`
   consumes external device resources, `consume_count` increases,
   `copied_bytes=0`, controlled expert overwrite changes logits, baseline
   GPU/CPU parity holds; native fallback counters match intentional partial
   binding and report zero on full coverage; stale generation/reentrancy and
   wrong-thread/context calls reject atomically; errors/panics/cancellation
   clean up with zero native/budget residue.
2. Hub-coordinated review of API compatibility, migration and dependency pin.
3. RAMforge implementation of [`ADAPTER_DESIGN.md`](ADAPTER_DESIGN.md) with
   existing CPU R11.8 and quiescent R12.3 regressions preserved, then
   workspace checks/tests and focused hardware evidence.
4. Manual validation remains `NOT TESTED` unless explicitly performed/reported
   by the user.

## 4. Current campaign disposition

No suitable public contract was available at `2026-12-19T07:52Z`; RAMforge
did not implement against private/unpublished APIs and kept pin `52dd15a`.
This campaign therefore records the contract matrix/design, delivers bounded
RAMforge-owned admission/budget/lifecycle hardening and real RTX 3050
quiescent-boundary regression evidence, and publishes this handoff through the
Hub and tracking issue #11 / handoff issue #10.


## 5. Resolution — contract published and adopted (`2026-12-19`)

forgeCORE published public revision
`55166f98327187c45be245c7b734e90555ab2192` with the additive callback-scoped
CUDA demand contract and native model-storage fallback counters, backed by
RTX 3050 F32 `tiny-qwen2moe` hardware tests (`cuda_expert_demand_streaming_real`
3/3) and R12.3/R13/R15 regressions. RAMforge independently inspected the
public API/docs/native patch/tests, rebuilt a manifest-verified 13-patch native
toolchain, updated its pin, and implemented the callback-scoped CUDA adapter
and service integration. RTX 3050 evidence now proves actual post-top-k demand,
native external consumption (`78` consumptions, `copied_bytes=0`), GPU/CPU
parity, corrupt-upload sensitivity, fallback zero on full binding and positive
on partial binding (`9` consumptions/`4608` bytes), failure/stale-generation/
budget rollback, and zero native/host/device residue.

Remaining non-goals/limitations: non-fixture F32 real-model callback
validation; F16/BF16/quantized CUDA external-expert parity; async
SSD→RAM→VRAM overlap; in-flight decode cancellation hardware test;
performance claim. Manual validation NOT TESTED. The contract requirements
above are retained as the acceptance specification that was satisfied.
