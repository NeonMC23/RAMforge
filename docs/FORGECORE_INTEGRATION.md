# forgeCORE → RAMforge integration contract

**Status:** current reference (2026-12-23; FC-ASYNC-06 host-resident expert memory & native MoE cache provider adoption: forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02` dependency pin with unchanged native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` and manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`; additive `ModelOptions::host_resident_tensor_patterns` and `ContextOptions::moe_cache_size`/`moe_cache_cpu_share` expose native host tensor placement and bounded device MoE caching without native changes. Earlier FC-ASYNC-05 MXFP4/provider async upload and FC-ASYNC-04 bounded CPU contracts remain. Existing public Rust API/C ABI/layouts/contract versions remain compatible/additive; no native change. FC-ASYNC-06 validation scope is in `docs/research/FC_ASYNC_06_HOST_RESIDENT_EXPERT_MEMORY_AND_SUSTAINED_INFERENCE_2026-12-23/README.md`.)

RAMforge consumes the safe Rust facade of the independent
[forgeCORE](https://github.com/NeonMC23/forgeCORE) repository. This document
records the exact dependency pin, the supported consumer-facing surface, the
ownership boundary, fresh-checkout requirements, and the deliberate upgrade
procedure.

## 1. Dependency declaration

RAMforge declares one direct forgeCORE dependency in the workspace manifest:

```toml
[workspace.dependencies]
forge-core = { git = "https://github.com/NeonMC23/forgeCORE.git", rev = "fce6ffce74214aef90be996d4854395aaf85ca02", package = "forge-core" }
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
- Public revision `fce6ffce74...` is the FC-ASYNC-06 provider revision: it is
  additive on FC-ASYNC-05 (`391c627c...`) and exposes two generic loader/context
  knobs without changing native code: `ModelOptions::host_resident_tensor_patterns`
  (validated regex patterns forwarded as native `tensor_buft_overrides` with the
  CPU buffer type) and `ContextOptions::moe_cache_size` /
  `ContextOptions::moe_cache_cpu_share` (forwarded to the existing native
  `llama_context_params` MoE cache fields for host-resident routed experts).
  The FC-ASYNC-05 `DType::MXFP4 = 39` and provider-owned async expert-demand
  upload API remain intact, as do FC-ASYNC-01–03 async job/publication
  foundations and FC-N14/FC-N15 ExpertStreaming hardening (native manifest
  `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`,
  14 patches / 30 files); existing public API/C ABI/layout/contract versions
  are unchanged/additive; upstream pin remains `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5`. Earlier FC-ASYNC-05
  `391c627c...`, FC-ASYNC-03 `666ffa94...`, FC-ASYNC-02 `692d600...`,
  N2.3 `8fe14e3...` / manifest `65a4b14b...` and `55166f98...` are historical.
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
| Async expert-transfer H2D consumer (contract version 1) | `forge_core::{GpuRuntime, GpuBuffer, GpuExpertTransferJob, GpuExpertTransferState, GpuExpertTransferSnapshot, GpuTransferAccounting, GPU_EXPERT_TRANSFER_CONTRACT_VERSION}` via `ramforge-runtime::CudaExternalExpertManager` async methods and `CudaAsyncExpertTransfer*` reports/snapshots. RAMforge owns bounded pending/staging admission, separate `DeviceMemoryBudget` charge, policy ids, pinned staging/device owner lifetime, completion polling/registration orchestration, explicit quiescent-boundary bind and fail-closed retention; forgeCORE owns provider identity, explicit native retention, provider stream/fence, completion proof, shutdown gating and completion-time accounting. Scope is owned runtime-minted `HostPinned` → owned writable `DeviceLocal` H2D on one runtime/device/owner thread for validated F32 routed expert slices; no borrowed host, views, D2H/D2D/H2H, in-flight cancellation, automatic publication, scheduler/prefetch/overlap, device-loss recovery or performance claim. FC-ASYNC-03 adds bounded all-or-nothing publication groups over this contract: explicit provider completion -> native registration -> explicit `publish_async_expert_group` binding separation, group/member progress reports, refusal of generic binding for unpublished group resources, cleanup barrier until publish/discard, partial-group `FailedRetained` plus safe-member discard, lifecycle/cancellation-stage reports, fail-closed refusal of new sync/async registration/binding/overwrite after async failure, and release/drain metadata hardening. Validated on RTX 3050 `tiny-qwen2moe` F32 fixture including group publish parity and real post-submit registration-failure injection; see `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/README.md` (FC-ASYNC-02 report remains historical). |
| R12.4 CUDA paged-KV (model-level, M1/M2/R15/M3) | `forge_core::{GpuPagedKvLayout, GpuPagedKvBlockDescriptor, GpuPagedKvCowDestination, GpuPagedKvCopyOperation, NativeStreamingReleaseCompletion}` and `Context::gpu_paged_kv_*` via `ForgeCoreContextOptions::paged_kv` and `ForgeCoreSession` forwarding methods; RAMforge `CudaPagedKvManager` owns block-pool policy, reuse/eviction, shared-owner tracking, assignment generations, VRAM reservations and cleanup while forgeCORE owns native resources/generations/leases/observations. M3 consumes R14 `gpu_paged_kv_release_block_with_completion`, `gpu_paged_kv_release_completion`, `gpu_paged_kv_copy_block`, `gpu_paged_kv_fork_sequence`, `gpu_paged_kv_cow_prepare_write` and `gpu_paged_kv_shared_blocks`; release finalization requires exact completion `Destroyed` plus owner-buffer quiescence. Model-level fork/COW synchronize the unchanged sequence table via public `gpu_paged_kv_bind_sequence` and clone native cell metadata for fork via public `Context::memory()`/`Memory::copy_seq` (no K/V payload copy) to satisfy R14 native committed-token invariants. M3.1 admission planning separately estimates logical page growth and deduplicated COW spare-block demand from live shared/immutable ownership, reports both in admission decisions/rejections and adds `cow_spare_capacity_insufficient`; manager/budget allocation remains authoritative. No direct `forge-sys`/ggml access or host-staged copy fallback. |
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
- with forgeCORE's 14-patch / 30-changed-file native series applied
  (patches `0001`–`0014`; manifest SHA-256
  `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`; applied
  `ggml/src/ggml-cuda/ggml-cuda.cu` SHA-256
  `364cb4f63945a7dbbd745fed4b6ba46510f7d1565ff893f60f3ab38c82778e82`,
  `src/llama-context.cpp` SHA-256
  `210707682e389e55701f4dc933f143e606a4b898b3807e0662c51dc03c020a79`, and
  `src/llama-kv-cache.cpp` SHA-256
  `c5b31f0cd049fa8839323c87c3868f0761f8867d8a3dcdcee0de8d841ba11426`;
  patch 0007 templates the stream FFI guard, patch 0010 wraps CUDA expert
  pointer-table allocation cleanup, and patch 0014 adds paged-KV CUDA metadata
  stream ordering). CPU libraries `libllama.so.1.2.0`, `libggml.so.1.3.0`,
  `libggml-base.so.1.3.0`, `libggml-cpu.so.1.3.0` under `build/bin` and CUDA
  `build-cuda/bin/libggml-cuda.so.1.3.0` are required (reference SHA-256
  `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`). The fresh candidate native tree built and
  validated for this campaign is `/var/tmp/forge-async02-native` and is
  installed at the canonical sibling `/home/neon/Documents/CODE LOCAL/forge/native`;
  the previous N2.3 tree is preserved at
  `/var/tmp/ramforge-native-n23-backup-2026-12-23` and must not be mixed with
  candidate artifacts. R14's
  copy/fork/COW uses the existing R12.0 D2D transfer and R13 CUDA-event paths;
  the callback-scoped CUDA dynamic-expert contract and async expert H2D jobs
  use this CUDA-enabled native build.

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
  retains unresolved pending blocks. Model-level fork binds and validates the
  destination placeholder before syncing the source at the same future
  generation, so stale destination metadata fails typed without mutating the
  source; later failures roll back the proven placeholder and surface rollback
  errors. Model-level fork/COW use public forgeCORE R14 APIs plus the public
  `Memory::copy_seq` cell-position metadata sync required by native
  `paged_kv_set_sequence` for committed prefixes; this does not copy K/V
  payload bytes. COW preparation is transactional but synchronous with
  targeted waits, rolls spare blocks back on allocation/native-sync failure
  and aligns manager generation if an unexpected native COW result requires a
  restore; it does not provide `Send + Sync` completion handles or full
  real-model COW decode proof. A narrow Qwen2.5-1.5B RTX 3050 fork/one-token
  auto-COW parity test plus deterministic failure-injection/rollback tests
  (with hardware async-copy/`Failed` completion injection still unavailable)
  are recorded in
  `docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`.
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
