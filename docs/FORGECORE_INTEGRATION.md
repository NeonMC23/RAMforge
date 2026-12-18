# forgeCORE → RAMforge integration contract

**Status:** current reference (2026-12-18; forgeCORE R14 dependency pin with R12.4 CUDA paged-KV M1/M2 hardening and R15 GPU operational orchestration).

RAMforge consumes the safe Rust facade of the independent
[forgeCORE](https://github.com/NeonMC23/forgeCORE) repository. This document
records the exact dependency pin, the supported consumer-facing surface, the
ownership boundary, fresh-checkout requirements, and the deliberate upgrade
procedure.

## 1. Dependency declaration

RAMforge declares one direct forgeCORE dependency in the workspace manifest:

```toml
[workspace.dependencies]
forge-core = { git = "https://github.com/NeonMC23/forgeCORE.git", rev = "52dd15a949915c27042aa3f603487ee4bf8dffba", package = "forge-core" }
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
| CUDA staging (advanced/backend-specific) | `Context` staged-layer/pending/standby/pool/invalidation methods and `forge_core::staging`; requires a matching CUDA native build and returns explicit errors when unsupported |
| R12.0 GPU runtime adapter | `forge_core::{GpuRuntime, GpuDeviceInfo, GpuBuffer, GpuStreamKind, GpuMemoryAccess, GpuError}` via `ramforge-runtime::gpu_runtime::R12GpuRuntime`; safe owner-thread runtime/device selection, reports, loaded-library inspection and explicit paged-KV procedure probing |
| R12.4 CUDA paged-KV (model-level) | `forge_core::{GpuPagedKvLayout, GpuPagedKvBlockDescriptor}` and `Context::gpu_paged_kv_*` via `ForgeCoreContextOptions::paged_kv` and `ForgeCoreSession` forwarding methods; RAMforge `CudaPagedKvManager` owns unique mutable ownership, block-pool states/reuse/eviction, assignment generations, device reservations and cleanup while forgeCORE owns native resources/generations/leases/observations. M2 relies on public owner `GpuBuffer::info().view_count` plus native lease/operation observations to detect actual deferred completion because released blocks disappear from `gpu_paged_kv_resources()`. No GPU block-copy/COW API exists at the pin and is explicitly rejected. |
| R15 GPU operational orchestration | RAMforge `gpu_runtime::discover_r12_gpu` (read-only forgeCORE device/driver discovery, no initialize/probe), `gpu_operational` (operational state model, bounded transitions/faults/recovery outcomes, capability/readiness assessment, cleanup orchestration), `gpu_admission` (pure typed preflight/admission and counters), `inference_service` operational status/preflight/recovery APIs and CLI `kv cuda-paged-status`. Uses only public forgeCORE device/runtime/paged-KV observations; forgeCORE retains device init, native registry/leases/generations/synchronization/cleanup ownership. |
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

- native upstream pin: `v0.5.0` / `7fe450e19305b828c199d602c23a8337aaa1f03b`;
- with forgeCORE's 11-patch series applied (`patches/0001`–`0011`, 29 changed
  files; R12.4 patch 0011 SHA-256
  `3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`) and
  `build/bin/libllama.so`/`libggml*.so` plus
  `build-cuda/bin/libggml-cuda.so` present.

The native tree is produced by forgeCORE's `scripts/setup-native.sh` and
`scripts/setup-native-cuda.sh` (see forgeCORE `docs/NATIVE.md`) or reused from
an existing build. It does not need to be inside the RAMforge repository or
checked out as a sibling at build time when `FORGE_LLAMA_DIR` is set; the
native tree is outside Cargo workspace resolution. At runtime/test time,
arrange `LD_LIBRARY_PATH` to include `$FORGE_LLAMA_DIR/build/bin` for CPU or
`$FORGE_LLAMA_DIR/build-cuda/bin` plus CUDA runtime libs for CUDA. Run
`scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` to verify the source
pin, applied R12.4-critical hashes, CPU libraries, CUDA artifact SHA-256 and
required R12.2–R12.4 procedure symbols before GPU validation. CPU-only builds
remain possible without initializing CUDA.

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
5. Run the full integration verification: workspace check, strict Clippy,
   `scripts/test.sh --workspace --locked`, expert-boundary tests, native smoke
   checks where prerequisites exist, and a fresh-target/fresh-Cargo-home
   resolution check when changing the pin source.
6. Commit and push the dependency update with the lockfile and contract test in
   the same coherent change; do not use a local `[patch]` bridge as the
   committed default.

## 7. Current limits

- Static expert placement remains CPU host-slab only; there is no real
  quantized CUDA expert execution, CUDA expert demand callback, async overlap,
  or within-layer prefetch benefit claim.
- CUDA staging requires the matching native CUDA build and hardware; local CPU
  runs do not claim GPU placement.
- forgeCORE native model/context/GPU/backend allocations remain outside
  RAMforge's host `MemoryBudget`/`SharedMemoryBudget`, which is a
  RAMforge-managed host logical ledger, not an RSS or VRAM cap. R12.4
  paged-KV blocks use a separate explicit per-device `DeviceMemoryBudget`
  reservation ledger; model/context/GPU allocations remain native-owned and
  outside that ledger.
- R12.4 model-level CUDA paged-KV is implemented for the documented vertical
  slice (Qwen2.5-1.5B Q4_0, F16 KV, full CUDA offload). M2 adds a bounded
  multi-sequence pool with unique mutable blocks, free-block reuse/LRU
  eviction, deferred-release quiescence accounting, combined host/device
  diagnostics and multi-sequence service lifecycle/CLI evidence. GPU prefix
  sharing/COW, quantized KV, MLA/SWA/PLE, multi-sequence block sharing, mixed
  CPU/CUDA paged placement, async kernel cancellation and performance claims
  remain unsupported. R12.2 dense streaming remains standalone F32 tensors
  only; R12.3 quantized experts remain unvalidated.
- forgeCORE R12.4 has no public GPU block-copy/COW primitive. RAMforge
  therefore rejects copy/fork requests explicitly and never emulates them via
  host staging. The required native contract is documented in
  `docs/research/R12_4_CUDA_PAGED_KV/CUDA_PAGED_KV_COW_CONTRACT.md`. Deferred
  paged-KV release completion is inferred from the retained owner buffers'
  public `view_count` reaching zero (plus zero native lease/operation state);
  a direct per-released-resource deferred-completion query remains absent from
  forgeCORE's public surface.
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
  kernel cancellation, and does not implement GPU COW even though the current
  R14 dependency exposes newer native copy/fork/deferred-release APIs. See
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/`.
- R11.6 contiguous native KV snapshot cache cannot be combined with R12.4
  paged KV; the service rejects that conflict rather than resolving it
  silently. Intra-decode page eviction and residency release APIs remain
  between-operation contracts only.
