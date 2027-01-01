# forgeCORE → RAMforge integration contract

**Status:** current reference (2026-12-31; **FC-TRANSFER-LIFECYCLE adoption**: forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1` dependency pin with native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` and unchanged **16-patch / 30-file** manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`. The selected revision is a descendant of the prior `10ed781...` pin and adds the additive transfer cancellation/abandonment, owner-thread retirement and session-retirement contracts: `GPU_CANCELLATION_CONTRACT_VERSION=1` (`GpuCancellationOutcome`, `GpuCancellationRequest`, `GpuCancellableSubmission`, cancellable submissions, `request_cancel` and explicit transfer/expert-job abandonment), `GPU_OWNER_RETIREMENT_CONTRACT_VERSION=1` (`GpuOwnerRetirementQueue`/`Outcome`/`Observation`), and `GPU_SESSION_RETIREMENT_CONTRACT_VERSION=1` (`GpuSessionRetirementObservation` plus session `retirement_observation`/`try_shutdown` shutdown gating). RAMforge consumes these on real execution paths: `CudaExternalExpertManager` cancellation requests, honest non-interruptible pending/cancellation outcomes, standalone async-job abandonment with retained budget/staging/drain via provider job records, grouped-job all-or-nothing abandonment rejection, lifecycle/snapshot diagnostics; `CudaPagedKvManager` owner-thread retirement of pending copies including base `GpuBuffer` owner lifetime, pending-copy guards against premature release/reuse/cleanup and retryable `try_shutdown()` (`Busy` pending, `DeviceUnavailable`/restart-required, `CleanupIncomplete`); and provider session retirement observations in paged-KV probes. RAMforge also adopts the intervening FC-PAGED-KV-D09/D10 additive scratch-pool APIs: `ForgeCoreSession` forwards `gpu_paged_kv_scratch_pool_observation` and `set_gpu_paged_kv_scratch_cache_limit`; `CudaPagedKvManager::cleanup` disables the idle scratch cache so released preimage buffers are destroyed before verified zero-owned-bytes shutdown (active leases remain protected), and paged snapshots expose a `scratch_pool` mirror with D09/D10 counters. No forgeCORE source, native patch series, canonical native tree, Studio or replay patch was modified. The prior FC-PAGED-KV compile-recovery/adoption validation records on `10ed781...` remain historical. RAMforge subsequently integrated the same provider lifecycle contracts into the callback-scoped `CudaDynamicExpertBridge` provider-async path (`GpuExpertDemandExecution` raw `GpuRuntime::submit_expert_transfer_cancellable` + `GpuExpertTransferJob::{request_cancel, abandon, query, wait_timeout, wait}` + `expert_transfer_record` owner-thread drain, with RAMforge-owned pinned staging/target/buffer/budget ownership and retryable `try_shutdown()`); bounded RTX 3050 dynamic lifecycle/race tests and actual NemoChonk partial-GPU acceptance (200 provider jobs, clean unload) passed on this pin. The `GpuExpertPendingUpload` wrapper API gap (no cancellation/abandonment/job-identity methods) is handed off as forgeCORE issue #37; no forgeCORE/native change was made. Earlier FC-ASYNC-06 `fce6ffce...` / 14-patch validation records remain historical.)

**N7.0 update (2027-01-01, partially validated — CPU/CUDA-linked/protocol
PASS, RTX partial/inconclusive due external GPU pressure):**
RAMforge's resource-aware `RequestScheduler` consumes existing RAMforge
observation/budget state (`GenerationResourceLimits`, bounded-CPU limits,
GPU execution admission/residency, `DeviceMemoryBudget`) and leaves native
allocation, generations, leases, retention and completion authority with
forgeCORE. No forgeCORE API, pin or native patch change was required and no
provider handoff was created.

RAMforge consumes the safe Rust facade of the independent
[forgeCORE](https://github.com/NeonMC23/forgeCORE) repository. This document
records the exact dependency pin, the supported consumer-facing surface, the
ownership boundary, fresh-checkout requirements, and the deliberate upgrade
procedure.

## 1. Dependency declaration

RAMforge declares one direct forgeCORE dependency in the workspace manifest:

```toml
[workspace.dependencies]
forge-core = { git = "https://github.com/NeonMC23/forgeCORE.git", rev = "2be18b38a3416c02d064f03235defc17a16af0b1", package = "forge-core" }
```

- The revision is an **immutable full 40-character commit SHA**, not a branch
  or tag. There is no automatic tracking of forgeCORE `main`.
- There is no local `[patch]` override, no `../forgeCORE` path dependency, and
  no environment-specific source override. `Cargo.lock` resolves `forge-core`,
  `forge-staging`, and `forge-sys` from the same pinned Git source.
- `ramforge-runtime` consumes `forge-core`; `ramforge-core` and
  `ramforge-cli` do not depend on forgeCORE directly. `forge-staging` and
  `forge-sys` are transitive implementation details of `forge-core`, never
  direct RAMforge dependencies.
- The crates remain version `0.1.0`; no crates.io publication or release tag is
  required for this Git-pinned integration.
- R14 supplies the stable ownership extension used by M3:
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1` and
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`.
- Public revision `2be18b38a3416c02d064f03235defc17a16af0b1` is a
  descendant of the prior `10ed781...` FC-PAGED-KV-D08/B3 + issue #25
  compile-correction baseline. It preserves the B1 populated paged-KV fork
  patch 0015 / `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`, the B2
  `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` generic Memory/state
  guards and mirror sync, the B3 expert group atomicity patch 0016 /
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`, and D08
  `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` transactional
  copy/COW destination bytes with `GpuOperationSafetyState::FailedRolledBack`.
  Additive provider hardening at this revision:
  - FC-PAGED-KV-D09/D10 bounded transactional preimage scratch-pool reuse and
    pressure-aware reclaim-and-single-retry on typed OOM, with additive
    `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`,
    `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1`,
    `GpuPagedKvScratchObservation` and
    `GpuPagedKv::scratch_pool_observation` /
    `set_scratch_cache_limit` (also via `Context`), no native change;
  - FC-TRANSFER-LIFECYCLE atomic/exclusive transfer endpoint reservation,
    durable retained-release accounting, blocked generic access paths and
    checked wait-timeout overflow fixes;
  - FC-TRANSFER-CANCELLATION `GPU_CANCELLATION_CONTRACT_VERSION = 1`:
    `GpuCancellationOutcome`, `GpuCancellationRequest`,
    `GpuCancellableSubmission<T>`, cancellable submission methods,
    `request_cancel` across async handles, paged-copy cancellation reporting
    and explicit caller abandonment for provider-scheduled transfer/expert-job
    handles (in-flight CUDA work is still not interruptible);
  - FC-TRANSFER-RETIREMENT `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`:
    `GpuOwnerRetirementQueue`, `GpuOwnerRetirementOutcome` and
    `GpuOwnerRetirementObservation` for owner-thread retirement of non-`Send`
    ggml-backed handles;
  - FC-SESSION-RETIREMENT `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1`:
    `GpuSessionRetirementObservation` and session `retirement_observation` /
    `try_shutdown` shutdown gating tied to handles retired through any queue;
  - FC-CONTEXT-RETIREMENT: Context-created `GpuPagedKvCopyOperation` remains
    intentionally caller-owned/unassociated (`retirement: None`) with no new
    Context tracker/shutdown API; callers retain base `GpuBuffer` owners and
    order Context/queue teardown on the owner thread.
  Native provenance remains **16 patches / 30 changed files** on unchanged
  upstream `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; manifest
  SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
  The FC-ASYNC-06 host-resident tensor placement/MoE-cache options, FC-ASYNC-05
  `DType::MXFP4 = 39`/provider async demand upload, FC-ASYNC-01–03 async
  foundations and N3.5-01 observation contracts remain intact. Earlier
  `10ed781...` (FC-PAGED-KV compile recovery), `fce6ffce...` / manifest
  `c6a3ac77...` (14/30), FC-ASYNC-05 `391c627c...`, FC-ASYNC-03 `666ffa94...`,
  FC-ASYNC-02 `692d600...`, N2.3 `8fe14e3...` / manifest `65a4b14b...` and
  `55166f98...` are historical.
  RAMforge adoption validation covers CPU unit/workspace tests, CUDA-linked
  tests, focused RTX 3050 lifecycle/retirement tests on the committed tiny
  fixtures, the dependency contract, and the unchanged 16-patch native
  verifier. No canonical native rebuild was required; the canonical sibling
  native tree is still the old 14-patch build. A subsequent bounded RTX 3050
  NemoChonk practical inference campaign on these unchanged pins is recorded
  in `docs/research/FC_PRACTICAL_NEMOCHONK_HYBRID_INFERENCE_2027-01-01/README.md`
  (16+128 real generation, cancellation/sampling/context and DeepSeek/external
  regressions; partial-GPU small-context only, with long-context/soak/manual
  validation deferred). A follow-up RAMforge-only campaign
  `docs/research/FC_MOE_RESIDENCY_EFFICIENCY_2027-01-01/README.md` adds generic
  request-bounded adaptive context sizing for host-resident automatic MoE-cache
  serving; it changes no forgeCORE/native pin, contract or native code.
- The pin is guarded by
  `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`.

## 2. Ownership boundary

| Responsibility | Owner |
|---|---|
| Native llama.cpp/ggml FFI, ABI/layout verification, safe model/context/batch/tensor/device abstractions, residency primitives, expert boundary and native consumption | **forgeCORE** |
| Memory budgets and accounting policy, cache/eviction policy, scheduling/prediction, residency decisions, runtime lifecycle and user-facing CLI/service control | **RAMforge** |
| Model mappings, inference graphs, kernels, KV allocation, backend execution | **llama.cpp/ggml**, wrapped by forgeCORE |

RAMforge does not link `forge-sys`, declare a direct `forge-sys` dependency,
or call llama.cpp/ggml FFI. forgeCORE has no dependency on RAMforge types or
policies. GGUF metadata inspection remains deliberately duplicated in
`ramforge-core` for RAMforge's richer parser; see forgeCORE's
`docs/GGUF_OWNERSHIP.md` for that documented boundary.

## 3. Consumer-facing API surface used by RAMforge

The adapter implementations are
`crates/ramforge-runtime/src/forgecore.rs` and
`crates/ramforge-runtime/src/expert_boundary.rs`. Public types are re-exported
by `ramforge-runtime::lib.rs`. The surface below is the stable/advanced public
API documented by forgeCORE's `docs/API_COMPATIBILITY.md` and
`docs/EXPERT_BOUNDARY.md`; RAMforge does not reach into private modules,
generated ABI constants, or raw `forge_sys` symbols.

| Area | forgeCORE surface consumed by RAMforge |
|---|---|
| Model lifecycle and metadata | `Model::load`, `Model::load_with_options`, `ModelOptions`, `ModelLoadMode`, `GpuLayers`, `SplitMode`, device enumeration (`enumerate_devices`, `DeviceType`, `DeviceCaps`), metadata getters (`n_params`, `vocab_size`, `n_ctx_train`, `n_embd`, `n_layer`, `n_head`, `n_head_kv`, `description`, `size_bytes`), placement readback (`effective_gpu_layers`, `layer_device_type`, `output_device_type`), `memory_breakdown`, `tensor_storage`, `layer_staging_plan`, bounded `read_tensor_bytes` |
| Context lifecycle and CPU execution | `Context::open`, `ContextOptions`, effective-configuration getters (`n_ctx`, `n_ctx_seq`, `n_batch`, `n_ubatch`, `n_seq_max`, `n_threads`, `n_threads_batch`), `BatchBuilder`/`Batch` (including sequence ids and logits flags), `Context::decode`, `Context::logits`, `synchronize`, `set_n_threads`, causal attention control, state/sequence state size/export/import |
| Buffers and memory borrowing | `Context::memory()` returning the borrowed `Memory` handle for `clear`, sequence removal/copy/keep/shift/scale and position queries; buffers remain native facts/allocations rather than RAMforge policy objects; `BufferMemory`/`TensorStorageInfo` are read-only report facts |
| Residency interfaces | `Model::{instance_id, lifetime_state, residency_contract_version, release_mapping_pages, tensor_mappings, release_tensor_pages, prefetch_tensor_pages, sample_tensor_pages}`, `Context::lifetime_state`, `TensorMappingInfo`, `PageReleaseResult`, `ResidencyError`; contract version 1 is the between-operation quiescence boundary and does not authorize intra-decode eviction |
| Observation and diagnostics | `ContextOptions::{trace, routing}`, `ContextTraceOptions`, `TraceEvent`/`TraceSummary`, `NodeDispatchOptions`/events/summary and `set_dispatch_observer`, `ExpertRoutingOptions`/observations/summary; bounded CPU/pin-specific diagnostics, not proof of reads, faults, or release safety |
| Expert boundary (contract version 1) | `Model::{expert_info, expert_tensors}`, `ExpertTensorInfo`/`ExpertPlacement`, `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts, expert_bindings, set_expert_demand_handler, clear_expert_demand_handler, expert_boundary_events, take_expert_boundary_events, clear_expert_boundary_events, expert_boundary_summary, expert_lifecycle_state}`, `ExpertDemandHandler`, demand/release request/outcome and lifecycle types; CPU host-slab static placement only, callbacks synchronous on the decode thread, shared tensors classified but not bindable, no GPU/VRAM/async-overlap/prefetch claim |
| Callback-scoped CUDA external-expert demand (public `55166f9`, contract version 1) | `GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`, `GpuExpertUploadReport`, `GpuExpertBufferDescriptor`, `Context::{set,clear}_gpu_expert_demand_handler`, native `EXPERT_FALLBACK_CONTRACT_VERSION = 1` observations via `Context::expert_fallback_observation` / `ExpertFallbackObservation`. RAMforge `CudaDynamicExpertBridge` owns demand/cache/admission policy, validated dtype/layout checks (`F32`, `Q4_K`, `Q5_0`, `Q8_0` with exact ggml row-size validation), host staging and separate per-device budgets, GPU/CPU placement-aware callback orchestration, diagnostics and fallback presentation; forgeCORE owns native callback dispatch/handle lifetime, device allocation/views, targeted H2D upload, resource identity/generations/leases, atomic bind/unbind/release-with-completion, native `MUL_MAT_ID` consumption and fallback counters. Validated on F32 `tiny-qwen2moe` and real local DeepSeek-Coder-V2-Lite Q4_K_M partial offload (3 GPU MoE layers, CPU fallback layers, 141 external consumptions, copied bytes 0, parity/fallback/corruption/cleanup evidence); Qwen3.8-177B `IQ2_S`/`IQ4_NL` rejected metadata-only before budget/device work — see `docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/`. |
| CUDA staging (advanced/backend-specific) | `Context` staged-layer/pending/standby/pool/invalidation methods and `forge_core::staging`; requires a matching CUDA native build and returns explicit errors when unsupported |
| R12.0 GPU runtime adapter | `forge_core::{GpuRuntime, GpuDeviceInfo, GpuBuffer, GpuStreamKind, GpuMemoryAccess, GpuError}` via `ramforge-runtime::gpu_runtime::R12GpuRuntime`; safe owner-thread runtime/device selection, reports, loaded-library inspection and explicit paged-KV procedure probing |
| Async expert-transfer H2D consumer (contract version 1) | `forge_core::{GpuRuntime, GpuBuffer, GpuExpertTransferJob, GpuExpertTransferState, GpuExpertTransferSnapshot, GpuTransferAccounting, GPU_EXPERT_TRANSFER_CONTRACT_VERSION}` via `ramforge-runtime::CudaExternalExpertManager` async methods and `CudaAsyncExpertTransfer*` reports/snapshots. RAMforge owns bounded pending/staging admission, separate `DeviceMemoryBudget` charge, policy ids, pinned staging/device owner lifetime, completion polling/registration orchestration, explicit quiescent-boundary bind and fail-closed retention; forgeCORE owns provider identity, explicit native retention, provider stream/fence, completion proof, shutdown gating and completion-time accounting. Scope is owned runtime-minted `HostPinned` → owned writable `DeviceLocal` H2D on one runtime/device/owner thread for validated F32 routed expert slices; no borrowed host, views, D2H/D2D/H2H, automatic publication, scheduler/prefetch/overlap, device-loss recovery or performance claim. FC-TRANSFER-LIFECYCLE adoption adds cancellable submission with pre-submission cancellation, honest non-interruptible `request_cancel` outcomes, explicit abandonment for standalone async uploads (provider-owned retained completion drained from provider job records; grouped publication jobs reject independent abandonment to preserve all-or-nothing group semantics), and lifecycle/snapshot diagnostics for running, cancellation-requested, abandoned-retained, shutdown-blocked, failed-retained/restart-required and fully-released-terminal states. In-flight CUDA copies are requested, not interrupted. FC-ASYNC-03 adds bounded all-or-nothing publication groups over this contract: explicit provider completion -> native registration -> explicit `publish_async_expert_group` binding separation, group/member progress reports, refusal of generic binding for unpublished group resources, cleanup barrier until publish/discard, partial-group `FailedRetained` plus safe-member discard, lifecycle/cancellation-stage reports, fail-closed refusal of new sync/async registration/binding/overwrite after async failure, and release/drain metadata hardening. Validated on RTX 3050 `tiny-qwen2moe` F32 fixture including group publish parity and real post-submit registration-failure injection; see `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/README.md` (FC-ASYNC-02 report remains historical). |
| Transfer cancellation, owner-thread retirement and session retirement (contract versions 1) | `forge_core::{GpuCancellationRequest, GpuCancellationOutcome, GpuCancellableSubmission, GpuOwnerRetirementQueue, GpuOwnerRetirementOutcome, GpuOwnerRetirementObservation, GpuSessionRetirementObservation, GPU_CANCELLATION_CONTRACT_VERSION, GPU_OWNER_RETIREMENT_CONTRACT_VERSION, GPU_SESSION_RETIREMENT_CONTRACT_VERSION}` via `CudaExternalExpertManager`, `CudaPagedKvManager` and `R12GpuRuntime::probe_cuda_paged_kv`. RAMforge owns drain scheduling/cancellation policy/admission/budgets/orchestration/cleanup/diagnostics; forgeCORE owns native lifetime/synchronization/completion/retention/retirement/quarantine. Verified on CPU plus bounded RTX 3050 tests covering pre-submission cancel, non-interruptible pending cancellation, standalone abandonment/drain, model-level pending-copy owner-thread retirement with base-owner retention and retryable shutdown, and standalone provider session retirement observations. No claim that pending native CUDA work is interrupted. |
| Callback-scoped dynamic-expert provider upload lifecycle (FC-TRANSFER-LIFECYCLE adoption) | `forge_core::{GpuExpertDemandHandler, GpuExpertDemandExecution, GpuCancellationRequest, GpuCancellableSubmission, GpuCancellationOutcome, GpuExpertTransferJob, GpuExpertTransferJobId, GpuExpertTransferState, GpuRuntime}` via `CudaDynamicExpertBridge`/`CudaDynamicExpertHandler`. RAMforge owns callback orchestration, cancellation policy, staging/target/budget retention, pending-upload accounting, owner-thread drain scheduling and diagnostics; forgeCORE owns native callback dispatch, provider job identity/endpoints/retention, completion fence/proof, provider abandonment worker and terminal history. RAMforge allocates pinned staging and device target owners, submits with `submit_expert_transfer_cancellable`, validates completion snapshots, requests cancellation honestly, abandons pending jobs on callback cancellation/return, and drains terminal records on the owner thread before releasing buffers/budgets; retryable `try_shutdown()` returns `Busy`/`DeviceUnavailable`/clean. Non-`Send` `GpuExpertDemandExecution<'_>` remains callback-confined; `Send` provider jobs use provider abandonment (no duplicate retirement queue). Provider wrapper API gap handed off as forgeCORE issue #37. Validated by RTX 3050 dynamic lifecycle tests and bounded NemoChonk partial-GPU acceptance. |
| Resource-aware request scheduling (N7.0, RAMforge-owned) | No new forgeCORE surface consumed. `RequestScheduler` derives logical request reservation envelopes from existing RAMforge resource guards and observes host/device availability from existing RAMforge generation/GPU admission/residency/`DeviceMemoryBudget` state; forgeCORE remains authoritative for native allocation, ownership, retention, synchronization and completion. No provider workaround or handoff. |
| R12.4 CUDA paged-KV (model-level, M1/M2/R15/M3 + FC-PAGED-KV B1/B2/B3/D08 adoption) | `forge_core::{GpuPagedKvLayout, GpuPagedKvBlockDescriptor, GpuPagedKvCowDestination, GpuPagedKvCopyOperation, GpuPagedKvMirrorIntegrityObservation, GpuOperationObservation, GpuOperationSafetyState, MemoryMutationIntegrityObservation, NativeStreamingReleaseCompletion}` and `Context::gpu_paged_kv_*`/`memory_mutation_integrity` via `ForgeCoreContextOptions::paged_kv` and `ForgeCoreSession` forwarding methods; RAMforge `CudaPagedKvManager` owns block-pool policy, reuse/eviction, shared-owner tracking, assignment generations, VRAM reservations and cleanup while forgeCORE owns native resources/generations/leases/observations, mirror coherence and transaction safety. M3 consumes R14 `gpu_paged_kv_release_block_with_completion`, `gpu_paged_kv_release_completion`, `gpu_paged_kv_copy_block`, `gpu_paged_kv_fork_sequence`, `gpu_paged_kv_cow_prepare_write` and `gpu_paged_kv_shared_blocks`; release finalization requires exact completion `Destroyed` plus owner-buffer quiescence. Populated fork is the single provider transaction (no placeholder or `Memory::copy_seq`); provider fork/COW reconcile decode-owned mirror committed-token lag internally and generic Memory/state mutations are rejected while provider-owned paged-KV is active (RAMforge prechecks/guards generic paths and exposes explicit mirror integrity/sync). D08 copy/COW failures preserve `FailedRolledBack` versus `FailedRetained`/`ProcessRestart` in reports/errors and service operational state; COW destination bytes are provider-transactional. M3.1 admission planning separately estimates logical page growth and deduplicated COW spare-block demand from live shared/immutable ownership, reports both in admission decisions/rejections and adds `cow_spare_capacity_insufficient`; manager/budget allocation remains authoritative. No direct `forge-sys`/ggml access or host-staged copy fallback. FC-TRANSFER-RETIREMENT / FC-SESSION-RETIREMENT adoption retires model-level paged copies through `GpuOwnerRetirementQueue`: pending copies retain the owned stream, reserved destination/source base `GpuBuffer` owners and device budget, block premature release/reuse/cleanup, and finalize only after owner-thread drain proves terminal completion or rollback; `try_shutdown()` is retryable (`Busy` while owner-thread drain is pending, `DeviceUnavailable` after fail-closed failed-retained/process-restart, `CleanupIncomplete` for remaining blocks/sequences/budget). Snapshots/diagnostics expose retirement counts, pending-copy retention, shutdown gate, restart requirement and fully-released terminal state, plus a `scratch_pool` mirror of provider D09/D10 cached/active/reuse/pressure-reclaim counters; cleanup trims the idle scratch cache so released preimage buffers do not linger in runtime accounting. Provider standalone `GpuPagedKv` session retirement uses `retirement_observation()`/`try_shutdown()` and is surfaced in probe fields; Context-created copies remain unassociated and caller-owned, with base owner lifetimes retained by RAMforge. |
| R15 GPU operational orchestration | RAMforge `gpu_runtime::discover_r12_gpu` (read-only forgeCORE device/driver discovery, no initialize/probe), `gpu_operational` (operational state model, bounded transitions/faults/recovery outcomes, capability/readiness assessment, cleanup orchestration), `gpu_admission` (pure typed preflight/admission and counters), `inference_service` operational status/preflight/recovery APIs and CLI `kv cuda-paged-status`. Uses only public forgeCORE device/runtime/paged-KV observations; forgeCORE retains device init, native registry/leases/generations/synchronization/cleanup ownership. M3 adds pending-release completion, shared-block and COW diagnostics without changing R15 state/admission policy. |
| Error translation | forgeCORE `Error` and `ResidencyError` are translated into RAMforge's `ForgeCoreAdapterError` domain at the adapter boundary; RAMforge does not parse native internals or depend on private error strings |

`ramforge-runtime` re-exports selected forgeCORE value/event types for CLI and
service diagnostics; no new RAMforge abstraction layer wraps forgeCORE beyond
the existing `ForgeCoreModel`/`ForgeCoreSession` adapter and
`ExpertBoundaryBridge`.

## 4. Native runtime prerequisite

`forge-core` links the pinned native llama.cpp/ggml build. The Rust crate is
fetched from Git by Cargo, but native shared libraries still come from a
prebuilt native tree selected by `FORGE_LLAMA_DIR` (default in
`scripts/test.sh`: sibling `../native`, then `/var/tmp/forge-native`):

- native upstream pin: `b13531` / `517de4be6d22b2a9d6612a384d8d4520ba519cd5`;
- with forgeCORE's **16-patch / 30-changed-file** native series applied
  (patches `0001`–`0016`; manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; applied
  `ggml/src/ggml-cuda/ggml-cuda.cu` SHA-256
  `364cb4f63945a7dbbd745fed4b6ba46510f7d1565ff893f60f3ab38c82778e82`,
  `include/llama.h` SHA-256
  `8056ea7c256c4ffb3a4e134064b4cec1cd2486e1740f1a9a386133549140651f`,
  `src/llama-context.cpp` SHA-256
  `30185c017ec9a49d0fa094a17b12dd5cb00c35f760cf5f7c16912f6843f4f30e`, and
  `src/llama-kv-cache.cpp` SHA-256
  `8a2efa0d90268ee1ad7f7b926ff4ed7cee2be35a21e4c3c66e10a2244c9a8ebd`;
  patch 0015 adds atomic populated paged-KV fork and patch 0016 adds atomic
  model-level expert group bind/replace/unbind). CPU libraries
  `libllama.so.1.2.0`, `libggml.so.1.3.0`, `libggml-base.so.1.3.0`,
  `libggml-cpu.so.1.3.0` under `build/bin` and CUDA
  `build-cuda/bin/libggml-cuda.so.1.3.0` are required. The carried-forward
  CUDA artifact reference SHA-256 is
  `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`
  (validated pre-0015/0016 build; patches 0015/0016 add no `ggml-cuda` source;
  the 16-patch rebuild/digest is **NOT EXECUTED/verified**). The canonical
  sibling native tree `/home/neon/Documents/CODE LOCAL/forge/native` is still
  the 14-patch FC-ASYNC-06 tree and must not be mixed with a future 16-patch
  build until separately rebuilt and verified. R14's copy/fork/COW uses the
  existing R12.0 D2D transfer and R13 CUDA-event paths; callback-scoped CUDA
  dynamic-expert contracts and async expert H2D jobs use this CUDA-enabled
  native build; the additive 0015/0016 C symbols are checked by
  `scripts/verify-native-r124.sh`.

The native tree is produced by forgeCORE's `scripts/setup-native.sh` and
`scripts/setup-native-cuda.sh` (see forgeCORE `docs/NATIVE.md`) or rebuilt
cleanly from the pinned target and manifest. It does not need to be inside the
RAMforge repository or checked out as a sibling at build time when
`FORGE_LLAMA_DIR` is set; the native tree is outside Cargo workspace
resolution. `forge-sys` and `scripts/test.sh` honor `FORGE_LLAMA_BUILD_DIR`
(default `build`; `build-cuda` for CUDA). At runtime/test time, arrange
`LD_LIBRARY_PATH` to include `$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin` for
CPU or `build-cuda/bin` plus CUDA runtime libs for CUDA. Run
`scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` to verify the source
pin, applied R12.4-critical hashes, CPU libraries, CUDA artifact SHA-256 and
required R12.2–R12.4 procedure symbols before GPU validation. CPU-only builds
remain possible without initializing CUDA. Do not mix old `v0.5.0`/13-patch
libraries or Cargo targets with the N2.3 baseline; rebuild/relink cleanly.

## 5. Fresh checkout instructions

No sibling forgeCORE source checkout is required for Cargo dependency
resolution: Cargo fetches the pinned revision from GitHub. A network connection
(or an existing Cargo Git cache containing that exact revision) and a working
Git credential configuration are required if the repository is private; Cargo's
error identifies the exact URL and revision and never falls back to a local
path.

```sh
git clone https://github.com/NeonMC23/RAMforge.git
cd RAMforge

# Provide the pinned patched native build (for example an existing
# /var/tmp/forge-native, or run forgeCORE's scripts/setup-native.sh in a
# separate working directory and point FORGE_LLAMA_DIR at that tree).
export FORGE_LLAMA_DIR=/path/to/patched-native-tree

# Fetch the pinned forgeCORE Git revision and locked crates.
cargo fetch --locked

# Build and verify the workspace against the Git-pinned dependency.
cargo check --workspace --locked
scripts/test.sh --workspace --locked

# Optional deterministic fixture-backed adapter tests:
FORGE_TEST_MODEL=/path/to/tiny-llama.gguf scripts/test.sh --workspace --locked
```

The deterministic `tiny-llama.gguf` fixture is available in forgeCORE's
`crates/forge-core/tests/fixtures/gguf/` when a local forgeCORE test fixture
is convenient, but it is optional input to `FORGE_TEST_MODEL`, not a build
dependency. Real-model tests additionally require an explicitly supplied local
GGUF path (`FORGE_TEST_MODEL`, `FORGE_GPTNEOX_MODEL`,
`FORGE_DEEPSEEK_MODEL`, etc.) and are ignored by default.

## 6. Deliberate forgeCORE upgrade procedure

1. Select a verified forgeCORE commit: hosted CI (docs/fixtures, CPU
   verification and MSRV) must pass, the native pin/patch must be verified,
   and the public API compatibility contract must be satisfied.
2. Update the `rev` in the workspace `Cargo.toml` to the full 40-character
   commit SHA (never a branch or tag).
3. Update `EXPECTED_FORGECORE_REV` in
   `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs` and any
   documentation pin references.
4. Regenerate `Cargo.lock` (for example with `cargo metadata --format-version 1`
   or `cargo update`) and confirm only the forgeCORE package source entries
   changed as intended; review `git diff Cargo.lock`.
5. Rebuild the pinned native CPU/CUDA trees cleanly from the manifest, record
   the actual canonical CUDA artifact digest, and update
   `scripts/verify-native-r124.sh` (manifest/patch/applied source hashes,
   SONAMEs and reference digest), `crates/ramforge-runtime/src/gpu_runtime.rs`
   native/forgeCORE constants and comment,
   `crates/ramforge-runtime/src/runtime_intel/residency.rs` native pin, and
   current-reference documentation.
6. Run the full integration verification: workspace check, plain Clippy
   (strict Clippy remains subject to documented pre-existing lint status),
   `scripts/test.sh --workspace --locked` on CPU and `build-cuda` with
   `FORGE_LLAMA_BUILD_DIR`, `scripts/verify-native-r124.sh`, expert-boundary
   tests, native smoke checks where prerequisites exist, and a
   fresh-target/fresh-Cargo-home resolution check when changing the pin
   source.
7. Commit and push the dependency update with the lockfile, contract test,
   verifier/metadata/script migration and documentation in the same coherent
   change; do not use a local `[patch]` bridge as the committed default.

## 7. Current limits

- FC-ASYNC-03 adoption/validation (2026-12-23) establishes the provider pin
  `666ffa94...` and the bounded RAMforge multi-transfer/publication-group
  foundation on the unchanged native `b13531` + manifest `c6a3ac77...` tree:
  explicit completion -> registration -> publication separation, bounded
  pending/staging/group capacity, partial-group failure retention and safe
  discard, cleanup barrier, lifecycle/cancellation-stage reports, fail-closed
  refusal of new registration/publication after async failure, RTX 3050 group
  publish logit parity (`max |Δlogit| = 0.0`) and real post-submit native
  registration-failure injection. It does **not** establish scheduler/overlap/
  prefetch/performance, automatic publication, in-flight cancellation, device-
  loss recovery, real-model/NemoChonk compatibility, quantized/F16/BF16 async
  experts or manual validation; those remain unsupported/untested/NO-GO.
  Previous FC-ASYNC-02 and N2.3 validation records remain historical; see
  `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/README.md`.
  The validation evidence below was recorded at earlier pins (including
  `55166f9`) and is historical where it names that pin.
- Async expert-transfer consumer scope (FC-ASYNC-02/03) is limited to bounded
  owner-thread F32 H2D uploads and publication groups on RTX 3050
  `tiny-qwen2moe`, explicit quiescent-boundary publication after polling/wait,
  and admission/budget/cleanup/failure diagnostics. It is not a pipeline
  scheduler and does not run transfer and compute concurrently; no throughput/
  latency improvement is claimed.
- Expert streaming has four distinct validated scopes: R11.8 CPU
  callback-scoped dynamic expert execution (including real
  DeepSeek-Coder-V2-Lite Q4_K_M CPU evidence); R12.3 quiescent-boundary CUDA
  external-expert binding on the F32 `tiny-qwen2moe` fixture; the public
  `55166f9` callback-scoped CUDA dynamic-expert demand contract on the same
  F32 `tiny-qwen2moe` fixture; and REAL-MOE-CUDA-VALIDATION real local
  DeepSeek-Coder-V2-Lite Q4_K_M partial-offload CUDA callback execution on
  RTX 3050 (`gpu_layers=4`: layers 24–26 GPU, CPU layers 0–23 native
  fallback; dtypes `Q4_K`/`Q5_0`/`Q8_0`; 141 external consumptions, copied
  bytes 0, exact partial-GPU baseline parity, corruption sensitivity,
  per-tensor fallback arithmetic, failure/stale/budget cleanup). Qwen3.8-177B
  `qwen4exp`/`IQ2_S`/`IQ4_NL` remains metadata-only rejected and was not
  executed. F16/BF16/other quantized routed dtypes, full-model GPU offload,
  async SSD→RAM→VRAM overlap, in-flight cancellation and performance
  improvement remain unclaimed; see
  `docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/`.
- CUDA staging requires the matching native CUDA build and hardware; local CPU
  runs do not claim GPU placement.
- forgeCORE native model/context/GPU/backend allocations remain outside
  RAMforge's host `MemoryBudget`/`SharedMemoryBudget`, which is a
  RAMforge-managed host logical ledger, not an RSS or VRAM cap. R12.4
  paged-KV blocks use a separate explicit per-device `DeviceMemoryBudget`
  reservation ledger; model/context/GPU allocations remain native-owned and
  outside that ledger.
- R12.4 model-level CUDA paged-KV is implemented for the documented vertical
  slice (Qwen2.5-1.5B Q4_0, F16 KV, full CUDA offload). M2 added a bounded
  multi-sequence pool with reusable blocks, free-block reuse/LRU eviction,
  deferred-release quiescence accounting, combined host/device diagnostics and
  multi-sequence service lifecycle/CLI evidence. M3 adds R14 per-resource
  release completion, native D2D block copy (zero host staging), sequence
  fork/shared-prefix ownership and transactional synchronous COW preparation.
  Quantized KV, MLA/SWA/PLE, mixed CPU/CUDA paged placement, async COW commit
  scheduling, in-flight kernel cancellation, host-staged copy fallback and
  performance claims remain unsupported. R12.2 dense streaming remains
  standalone F32 tensors only; R12.3 quantized experts remain unvalidated.
- M3 release completion is exact per `(resource_id, resource_generation)` and
  is never inferred from `deferred=true`, a successful release request, zero
  logical owners or a missing active resource entry. Blocks stay
  `pending-release` and charged until the completion reports `Destroyed` and
  owner buffers are quiescent; forced context-drop finalization likewise
  retains unresolved pending blocks. On the 2026-12-28 provider pin,
  populated model-level fork uses the single provider transaction
  `gpu_paged_kv_fork_sequence` (patch 0015); the obsolete placeholder +
  `Memory::copy_seq` workaround is removed. Provider fork/COW validate
  native/mirror coherence and reconcile decode-owned committed-token lag
  internally; RAMforge no longer performs source-generation rebinds or
  generic Memory mutations for paged-KV, and generic contiguous mutation
  paths fail closed while provider-owned paged-KV is active (B2). D08 makes
  copy/COW destination bytes transactional with provider-owned preimages and
  `FailedRolledBack` versus `FailedRetained`/`ProcessRestart` safety
  propagation; RAMforge retains destination records and escalates service
  state on unproven rollback/quarantine instead of freeing them. COW
  preparation remains synchronous with targeted waits and does not provide
  `Send + Sync` completion handles. Earlier M3/M3.x hardware evidence was
  recorded on the prior 14-patch pin and is historical. The prior `10ed781...`
  pin and RAMforge adoption `3c8a75c` were CPU-validated and subsequently passed
  the bounded RTX 3050 G1–G4 campaign. RAMforge now pins `2be18b3...` with the
  additive transfer cancellation/owner-thread retirement/session retirement
  contracts; pending paged copies are retired through
  `GpuOwnerRetirementQueue` and retain base owner `GpuBuffer` lifetimes/budget
  until terminal owner-thread drain. Pending CUDA work is still not
  interruptible, and no canonical 16-patch sibling native rebuild or
  NemoChonk/large-model/performance campaign is claimed; see
  `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md` and
  `docs/research/FC_TRANSFER_LIFECYCLE_CONSUMER_INTEGRATION_2026-12-31/README.md`.
- M3.1 adds pure COW-aware decode admission over the existing manager snapshot
  and `DeviceMemoryBudget`: logical page growth and unique shared/immutable
  page COW destinations are counted separately, deduplicated by physical block
  id, combined after reusable-free-block application, and checked against
  available/pending capacity. Decisions/rejections expose
  `logical_blocks_required`, `logical_new_blocks`, `cow_blocks_required`,
  `planned_physical_new_blocks`, `planned_physical_blocks_total`, reusable and
  pending-release diagnostics; COW-specific shortages return
  `cow_spare_capacity_insufficient`. Admission remains read-only/no
  reservation, concurrency is enforced by the existing manager/budget mutex at
  allocation time, and changed ownership/capacity after planning is rejected or
  rolled back by the authoritative manager boundary. Explicit low-level
  prepare/copy operations are not admission-gated. Automated RTX 3050 evidence
  and limitations are in
  `docs/research/R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md`; manual
  validation is **NOT TESTED**.
- M2 budget coordination keeps `SharedMemoryBudget`/`MemoryBudget` (host) and
  `DeviceMemoryBudget` (RAMforge-owned GPU blocks) as separate authorities.
  `BudgetCoordinator` only snapshots/attaches them side by side with explicit
  supported-metric notes; host reserved/committed/pending states are not
  fabricated, and native model/context/compute VRAM remains outside both
  ledgers. Device transitions are bounded-audited (`Reserve`, `Commit`,
  `CancelReservation`, `MarkPendingRelease`, `FinalizeRelease`) and retain the
  invariant that pending-release bytes stay charged until finalization.
- R15 adds a RAMforge operational view over the opted-in GPU runtime:
  explicit `uninitialized/initializing/ready/degraded/draining/cleaning_up/
  shutdown/failed` states with bounded histories, device-discovery vs
  runtime-initialized vs execution-usable vs native-paged-KV capability
  distinctions, typed admission before avoidable allocations (conservative
  pending-release/blocked-free/reusable-block/device-budget checks and
  reservation-boundary revalidation), sequence-local isolation/consistency
  verification, degraded/failed admission blocking, explicit cleanup/recovery
  staging and read-only CLI status inspection. It never replaces native
  execution/ownership, does not perform native device reset/context recovery or
  kernel cancellation, and added no GPU COW itself; M3 separately adopts the
  R14 ownership/copy/fork/COW APIs. See
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/` and
  `docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`.
- R11.6 contiguous native KV snapshot cache cannot be combined with R12.4
  paged KV; the service rejects that conflict rather than resolving it
  silently. Intra-decode page eviction and residency release APIs remain
  between-operation contracts only.
