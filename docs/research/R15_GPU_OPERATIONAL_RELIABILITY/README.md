# R15 — GPU runtime operational reliability, supervision and orchestration

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **implemented for the documented scope** — RAMforge-owned operational
state, readiness/capability assessment, admission/preflight, failure isolation,
explicit recovery reporting, deterministic cleanup/shutdown orchestration,
diagnostics and read-only CLI inspection for the opted-in R12.4 CUDA paged-KV
runtime. This is correctness/lifecycle evidence, not a performance claim.

> M3 continuation: forgeCORE R14 per-resource deferred-release completion,
> native D2D copy, sequence fork/shared ownership and transactional synchronous
> COW are integrated separately in
> [`../R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`](../R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md).
> R15's historical validation intentionally did not add COW; M3 now owns that
> scope and preserves R15 operational state/admission/cleanup behavior.

Boundary:

- **RAMforge owns** orchestration policy: operational state, admission,
  readiness/capability assessment, recovery bookkeeping, cleanup sequencing
  around public APIs, operational diagnostics and CLI reporting.
- **forgeCORE owns** native GPU execution, device discovery/initialization,
  native allocations, resource registries, generations, leases,
  synchronization, native cleanup/destruction guarantees and deferred-release
  semantics. RAMforge adds no raw FFI, native allocation, registry, lease,
  synchronization or deferred-release implementation.

## 1. Operational state model

`crates/ramforge-runtime/src/gpu_operational.rs` defines a RAMforge operational
view over the existing forgeCORE runtime, not a second native state machine:

| State | Meaning | Admits new work |
|---|---|---|
| `uninitialized` | No RAMforge GPU paged-KV runtime has been opened | no |
| `initializing` | Runtime open/probe/context/budget transaction in progress | no |
| `ready` | Runtime initialized, probe/context verified, manager/budget ready | yes |
| `degraded` | Runtime remains attached but cleanup/consistency verification failed or an operation escalated; retry cleanup/recovery possible | no |
| `draining` | Admissions stopped before cleanup | no |
| `cleaning_up` | Sequence/block/native/ledger/runtime cleanup running | no |
| `shutdown` | Verified cleanup completed and R12 runtime shutdown requested successfully | no |
| `failed` | Initialization failed (without live attachment) or cleanup/shutdown verification failed | no |

Validated transitions:

- `uninitialized|shutdown -> initializing` on explicit initialization;
  `failed -> initializing` is permitted only when no live attachment remains
  (explicit initialization retry) and records a new lifecycle generation.
  Conflicts from `initializing`/`ready`/`degraded`/`draining`/`cleaning_up`
  return typed `InitializationConflict`/`LifecycleConflict` errors without
  mutating state or history.
- `initializing -> ready` only after runtime/device/probe/context verification;
  `initializing -> failed` records the original failure cause.
- `ready -> degraded` for isolated-but-unverifiable operation failures;
  `ready|degraded -> failed` for runtime-wide unsafe conditions.
- `ready|degraded|failed -> draining -> cleaning_up` on cleanup/shutdown;
  `cleaning_up -> shutdown` only after verified cleanup; incomplete cleanup
  transitions to `degraded`; manager/native-verification/runtime-shutdown
  failures transition to `failed`.
- Repeated cleanup in `shutdown`/`uninitialized` is an idempotent no-op counted
  separately (`idempotent_cleanup_requests`) with no new state transitions.

The tracker keeps bounded transition history (`GPU_OPERATIONAL_HISTORY_CAPACITY
= 64`), lifecycle generation, transition/init/cleanup/recovery/shutdown
counters, last fault, last cleanup failure, last operation error, last recovery
outcome and notes. Histories never contain native registries or handles.

## 2. Device readiness and capability assessment

`gpu_runtime.rs` now captures public forgeCORE device fields (`state`,
`description`, capability bit list: host pageable/pinned, device memory, async
transfers, device-to-device, streams, events, registrations, peer-to-peer,
unified memory, host-to-host). `discover_r12_gpu(selector)` is a read-only
discovery call: it calls `GpuRuntime::new`, `driver_info`, `devices` and loaded
library hashing only. It never calls `initialize_device`, allocates GPU memory,
opens paged-KV, or probes native procedures. Evidence on RTX 3050 reports the
selected device as `state=discovered`, `initialized=false`, `available=true`,
`healthy=true`, with `runtime_initialized=false`, `execution_usable=false` and
native paged-KV capability `requires_probe`.

`GpuCapabilityAssessment` separates four concepts:

1. **Device discovery**: forgeCORE enumerates a matching CUDA device.
2. **Runtime initialization**: forgeCORE `initialize_device` returned an
   initialized device snapshot for the requested selector.
3. **Execution usability**: initialized, available, healthy, state
   initialized/available, and required DeviceMemory + Streams capabilities.
4. **Native R12.4 paged-KV capability**: standalone public `GpuPagedKv` probe
   result (`supported`/`unsupported`/...) plus model-level
   `gpu_paged_kv_open` verification. Generic CUDA presence or a compatible
   model layout is never treated as native feature support.

Service initialization runs the public probe and context open inside one
transaction; the assessment retains probe result, loaded CUDA library
path/SHA-256, device identity validation, context-open verification and explicit
reasons. `ServiceCapabilities` reports the assessed native capability; service
status/diagnostics report readiness and operational state separately.

## 3. Admission and preflight policy

`crates/ramforge-runtime/src/gpu_admission.rs` is a pure, read-only admission
evaluator plus bounded counters. Requests are typed
`GpuPagedKvAdmissionRequest::{BeginSequence, DecodeSequence, AllocateBlocks}`;
decisions carry accepted flag, operation, evaluated operational state/generation,
reusable-free-block application, logical blocks required/new logical blocks,
COW spare blocks required, total planned physical new/total blocks, new
blocks/bytes required, available bytes, pending-release bytes reserved/blocks,
active sequences, rejection and notes.

Evaluation gates, in order:

1. Operational state must be `ready`.
2. Runtime initialized, execution usable and native paged-KV capability
   `supported`; otherwise `capability_unavailable` with explicit reasons.
3. Device identity: runtime device present, manager device matches runtime,
   configured and requested selectors match the initialized device
   (`device_mismatch`).
4. Managed/native consistency snapshot must be `ok`
   (`managed_state_inconsistent`).
5. Block geometry and per-sequence context/sequence-slot limits:
   `context_limit_exceeded`, `invalid_sequence`,
   `sequence_slot_unavailable`, `block_geometry_invalid`,
   `invalid_configuration`.
6. Conservative capacity (M3.1 COW-aware):
   - logical growth = blocks needed for `committed + continuation` beyond
     existing sequence blocks; existing mapped pages whose physical block is
     shared by multiple sequence owners or natively immutable contribute one
     COW destination each when touched by the planned continuation range;
   - COW blocks are deduplicated by physical `block_id` across all planned
     positions/pages; logical-growth pages are fresh private pages and need no
     COW destination; logical growth and COW spare demand are reported
     separately (`logical_new_blocks`, `cow_blocks_required`) and combined into
     `planned_physical_new_blocks` / `planned_physical_blocks_total`;
   - only `reusable_free_blocks` (free and natively quiescent) reduce total
     physical new-block demand;
   - blocked-free blocks (leases/operations), mapped blocks and pending-release
     blocks are never assumed available;
   - required new bytes are compared with `DeviceMemoryBudget.available_bytes`;
     pending-release bytes remain charged and are excluded. Rejection is
     `pending_release_reserved` when pending bytes could cover the gap only
     after native completion, `cow_spare_capacity_insufficient` when COW spare
     demand is the specific shortfall and logical-growth-only demand fits, or
     `budget_insufficient` otherwise. Messages include
     logical/COW/planned-physical demand, available/capacity/used/pending/
     reusable/blocked details.
7. Accepted decisions include notes that only the RAMforge device ledger and
   quiescent free blocks are considered; native model/context/compute
   allocations are not estimated as RAMforge facts, and the manager/ledger/table
   revalidate at the actual reservation boundary. Admission remains read-only
   planning (no reservation acquired); concurrency is serialized by the existing
   manager/`DeviceMemoryBudget` mutex at the allocation boundary.

Service operations (`begin_sequence`, `decode_sequence`, single-sequence
`generate` begin/extension, probe initial capacity) call admission and record
decisions. `cuda_paged_kv_preflight` exposes read-only preflight without
incrementing counters or allocating. `GpuAdmissionState` tracks requests,
accepted, rejected, rejection counts by code, last decision/rejection and
manager/ledger boundary rejections (`boundary_rejections_total`,
`last_boundary_rejection`). A budget-rejected sibling never reaches
`CudaPagedKvManager::create_sequence`; in the RTX 3050 test the manager's
`budget_rejections_total` remains zero and existing sequences remain valid.

## 4. Failure isolation and recovery coordination

- **Initialization failure**: runtime/device/probe/context/budget errors are
  wrapped with their original cause; tracker enters `failed`, any created
  runtime is rolled back with public `shutdown`, and no attachment, manager,
  budget or capability success is retained. Explicit initialization retry from
  `failed` with no live attachment is allowed and visible in a new lifecycle
  generation.
- **Sequence-local failures**: decode/bookkeeping failure cancels only the
  failing sequence through public manager/native APIs, then verifies
  `CudaPagedKvManager::verify_consistency`; healthy sibling sequences remain
  mapped and decodable. The validation test induces an adapter-level decode
  failure on sequence 1 with an out-of-vocabulary token; sequence 1 is isolated
  and sequence 0 remains valid while operational state stays `ready`.
- **Escalation**: if cancellation or consistency verification fails, or normal
  generation cleanup is incomplete, the operation error is preserved inside
  `OperationEscalated` and operational state becomes `degraded` (or `failed` for
  cleanup failure), blocking new work until explicit recovery/cleanup.
- **Recovery**: `cuda_paged_kv_recover()` is explicit and observable. In
  `degraded`/`failed` it retries verified cleanup/shutdown (or clears a failed
  initialization with no live attachment) and records
  `GpuRecoveryOutcome`/counters; in `ready`/`shutdown`/`uninitialized` it
  reports a non-attempt outcome. RAMforge never claims in-place native device
  reset or context recovery because forgeCORE exposes no such safe public
  operation; recovery completes verified cleanup/shutdown, and reinitialization
  is a separate explicit request. No automatic retry loop or CPU fallback exists.

## 5. Cleanup and shutdown orchestration

`orchestrate_paged_kv_cleanup` in `gpu_operational.rs` is the single RAMforge
cleanup path used by service cleanup, recovery and unload fallback:

1. Block new admissions (`draining`), then enter `cleaning_up`.
2. For an attached runtime with session: call manager cleanup, which unbinds
   sequences, physically releases eligible blocks, drains pending releases,
   verifies managed/native consistency and RAMforge budget accounting.
3. If manager cleanup reports incomplete (e.g. deferred native owner views still
   held by a lease), preserve the report, transition to `degraded`, retain the
   attachment and return typed `CleanupIncomplete`; no shutdown/native claim is
   made and admissions stay blocked.
4. Verify public `R12GpuRuntime` stats before shutdown: owned/registered/device
   bytes, active leases/bindings and in-flight operations must be zero. Non-zero
   state is reported as `degraded` incomplete cleanup with the actual counters,
   not force-freed or fabricated.
5. Call public `GpuRuntime::shutdown`; failure transitions to `failed` and keeps
   the attachment for an explicit retry.
6. Only after verified cleanup + shutdown consume the attachment and transition
   to `shutdown`. Context-already-dropped calls explicitly state native paged-KV
   observations were unavailable; unload fallback after cleanup failure keeps
   the original error in service errors/fault history, finalizes RAMforge owner
   records only after dropping context, reports runtime pre-shutdown stats and
   never claims pre-drop native verification succeeded.

Repeated cleanup after `shutdown` is an idempotent no-op. Cleanup failure stages
are explicit: `operational_gate`, `manager_cleanup`, `native_verification`,
`runtime_shutdown`.

## 6. Diagnostics, status and CLI

`ServiceStatus` adds (serde-defaulted, stable field names):
`cuda_paged_kv_operational_state`, `_operational_generation`, `_operational`
(full bounded snapshot), `_capability` (full assessment), admission totals
(requests/accepted/rejected/boundary rejections), `_last_admission_rejection`,
`_operational_fault`, `_last_operational_error`, in addition to existing M2
pool/budget/cleanup fields.

`cuda_paged_kv_diagnostics()` returns, when configured/observed even after
shutdown: `paged_kv` (None without attachment), `combined_budget` (None without
attachment), `runtime` (None without attachment), `last_cleanup`, `cow_capability`,
`operational`, `capability`, `admission`, `last_cleanup_failure` and
`last_recovery_outcome`. Read-only methods (`status`, diagnostics, capability,
operational/admission snapshots, preflight) do not initialize or allocate GPU
resources and do not trigger a new native probe.

CLI `ramforge kv cuda-paged-status MODEL ... [--json]` is read-only:

- validates model/config/layout with existing preflight/layout helpers,
- performs forgeCORE device discovery only (no initialization/probe),
- reports device readiness, operational state `uninitialized`,
  `runtime_initialized=false`, `execution_usable=false`, native capability
  `requires_probe`, and `admission_evaluated=false` with an explicit note that
  live admission requires an initialized service runtime and ledger/pool facts;
- reports selected device state/initialized/available/healthy/capabilities and
  loaded CUDA library path/SHA-256 where observable.

Existing `kv cuda-paged-bench` and `kv cuda-paged-m2` commands are preserved.
Service-generated `ServiceError::Operational` and `ServiceError::AdmissionRejected`
are typed; service server error kinds add `operational` and
`admission_rejected`.

## 7. Validation summary

- Dependency/native state used for final R15 validation: forgeCORE currently
  pinned at `52dd15a949915c27042aa3f603487ee4bf8dffba` (R14 ownership extension,
  adopted during R15 by concurrent repository commit `cfb07dc`; the audit began
  at `c7d80731e0aabf830e402f87699c1d6dacb0509f`). R15 uses only safe public
  `forge-core` APIs and adds no forgeCORE changes/path override/direct
  `forge-sys` dependency. Verified `native-r1211` artifacts:
  CPU `libllama.so.0.5.0` SHA-256
  `2ecd6269c94a5b8441b59818e39697a407551998fd292bf577dd959208e65a1b`;
  CUDA `libggml-cuda.so.0.25.1` SHA-256
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`.
- CPU workspace in a clean detached worktree at code revision `cfb07dc`
  (`cargo test --workspace --locked -- --test-threads=1`): **1249 passed,
  0 failed, 109 ignored**. (Default parallel execution exposed a pre-existing
  timing-sensitive `async_streaming` coalescing test; during the later M3 audit
  that test was made deterministic with the existing worker-hold hook, and both
  serial and default-parallel full-workspace runs then passed.)
- R11.6 Qwen native KV state regression: **3/3 passed** (logit diff `0`,
  restored prefix tokens 4, state bytes 115,432, clean shutdown).
- R11.7 DeepSeek-Coder-V2-Lite CPU streaming regression: **1/1 passed**;
  baseline/first/second `[8913]`, reused 5, budget `291,117,788 -> 0`.
- Real RTX 3050 GPU suite `cuda_paged_kv_real`: **13/13 passed** (24.95 s),
  covering all 8 M1/M2 tests plus 5 R15 tests:
  - `cuda_paged_kv_r15_service_operational_admission_and_repeated_cleanup`:
    Ready assessment/probe/context verification; read-only preflight device
    mismatch with zero counter/allocations; budget rejection before manager
    allocation (`budget_rejections_total=0`, sibling remains valid); free-block
    reuse under full budget (`blocks_allocated_total=2`,
    `blocks_reused_total=2`, reusable applied 2, new blocks 0); cancel; cleanup
    -> Shutdown; repeated cleanup idempotent/no transitions; diagnostics
    retained after shutdown; preflight rejects RuntimeNotReady; recovery no-op.
  - `cuda_paged_kv_r15_initialization_failure_and_explicit_recovery`: bad
    selector fails initialization with original typed error, Failed state,
    no attachment/budget/pool capability residue; failed-init explicit recovery
    transitions Failed -> Shutdown with outcome/counters; deterministic
    reinitialization retry increments lifecycle generation/attempt/failure
    counters without leaking; unload clean.
  - `cuda_paged_kv_r15_degraded_cleanup_with_lease_and_recovery`: native lease
    defers block destruction; cleanup report incomplete preserves attachment,
    enters Degraded, pending-release bytes charged; admission rejects
    RuntimeNotReady with pending bytes reserved; recovery while lease held fails
    and records failed outcome; after lease drop recovery drains/verifies native
    and runtime state -> Shutdown; repeated cleanup idempotent; fault history
    preserved.
  - `cuda_paged_kv_r15_sequence_local_failure_isolated_and_sibling_preserved`:
    invalid-token decode failure on sequence 1 is isolated/cancelled with
    consistency ok; state stays Ready; sibling sequence 0 remains decoded;
    operational fault absent; admission counters accurate.
  - `cuda_paged_kv_r15_read_only_readiness_inspection_reports_uninitialized`:
    no runtime initialization, model config supported/layout 86,016 B, native
    capability `requires_probe`, admission not evaluated, selected device
    discovered.
- Read-only CLI `kv cuda-paged-status` ignored test: **1/1 passed**; JSON and
  human output report `state=uninitialized`, `runtime_initialized=false`,
  `execution_usable=false`, device `state=discovered`, `initialized=false`,
  model configuration supported, native capability `requires_probe`, admission
  `evaluated=false`, loaded CUDA library
  `/var/tmp/forge-toolchain/native-r1211/build-cuda/bin/libggml-cuda.so.0.25.1`
  SHA-256 `64c614...`; non-ignored missing-model test rejects without init.
- Post-R15 M3 audit revalidation on the same pin/native artifacts kept R15
  behavior green: workspace serial and default-parallel both **1249 passed,
  0 failed, 114 ignored**, `cuda_paged_kv_real` **13/13** with the
  `tiny-qwen2moe` CUDA fixture actually executed, M3 real **5/5**, R11.6
  **3/3**, R11.7 **1/1**, and CLI read-only status **1/1**. No R15 state,
  admission or cleanup policy was weakened; M3 added rollback/error hardening
  and deterministic failure-injection coverage documented in
  `../R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`.
- M3.1 COW-aware admission revalidation added: workspace serial and
  default-parallel **1255 passed, 0 failed, 115 ignored**, `cuda_paged_kv_m3_real`
  **6/6** (including the new real RTX 3050 COW-aware admission and
  manager-boundary enforcement test), `cuda_paged_kv_real` **13/13** with tiny
  fixture executed, CLI status **1/1**, R11.6 **3/3**, R11.7 **1/1**.
  Deterministic unit tests cover deduplication, multiple shared blocks,
  logical growth plus COW, reusable/pending capacity, read-only/no-reservation
  decisions and barrier-synchronized concurrent budget competition. Details:
  `../R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md`. Manual validation:
  **NOT TESTED** (automated evidence only).
- M1/M2 regressions remain green: real Qwen M1 benchmark tokens
  `[12095, 11, 323, 279]`, remap diff `0.0`, corruption diff `5.921073`, cleanup
  complete/budget 0; M2 benchmark tokens match baseline, reused blocks
  `[1,2,3,4]`, counter 4, evicted `[5]`, low-budget rejection and cleanup pass;
  M2 manager lease/quiescence/deferred/rollback tests and tiny-qwen2moe fixture
  lifecycle pass.

## 8. Limitations and native dependencies

- R15 itself did not add native device reset, context recovery, native
  allocation/registry/lease/synchronization internals, GPU block copy/COW or
  asynchronous kernel cancellation; its operational cleanup used the manager's
  public native/budget observations. M3 now integrates R14 deferred-release
  completion, native D2D copy, fork/shared ownership and transactional
  synchronous COW via public forgeCORE APIs (M3 retains no in-flight kernel
  cancellation or async COW scheduling claim). If a failure requires an
  unavailable native recovery operation, RAMforge exposes `degraded`/`failed`
  and explicit cleanup/recovery status instead of simulating recovery.
- Live admission needs an initialized service runtime; the read-only CLI status
  intentionally does not initialize one and therefore reports not evaluated.
- Observations are limited to public forgeCORE device/runtime/paged-KV APIs and
  the RAMforge device ledger. Native model/context/compute allocations remain
  outside RAMforge budget accounting.
- No performance, latency, throughput, overlap or CUDA-driver capability claim
  is made.

## 9. Evidence and reproduction

- Primary R15 evidence directory:
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/results/`:
  - `qwen1_5b_cuda_paged_status.json` — deterministic read-only CLI JSON
    (schema 1, operational `uninitialized`, device `discovered`/uninitialized,
    model configuration supported, native capability `requires_probe`,
    admission not evaluated);
  - `qwen1_5b_cuda_paged_status.log` — human read-only CLI output;
  - `r15_gpu_tests.log` — concise real RTX 3050 GPU suite summary;
  - `r15_cpu_tests_summary.log` — CPU/R11 regression summary.
- Historical M1/M2 evidence remains under
  `docs/research/R12_4_CUDA_PAGED_KV/results/`; R15 code revision for evidence
  is `cfb07dc9bea97235a5e4d0d2f6228303d43f5547` (our R15 commits:
  `ef6cfb9`, `e623bd2`, `02306a4`, `2d85725`; concurrent dependency commit
  `cfb07dc`).

Reproduction (clean worktree / current pin, CPU):

```sh
export FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211
export FORGE_LLAMA_BUILD_DIR=build
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib"
cargo test --workspace --locked -- --test-threads=1
```

Real GPU (RTX 3050) with current 12-patch native build:

```sh
export FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211
export FORGE_LLAMA_BUILD_DIR=build-cuda
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/targets/x86_64-linux/lib:/home/neon/.cache/ramforge-toolchain/root/usr/lib"
export FORGE_TEST_MODEL=/mnt/ssd-2tb/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf
export FORGE_TINY_QWEN2MOE="/home/neon/Documents/CODE LOCAL/forge/forgeCORE/crates/forge-core/tests/fixtures/gguf/tiny-qwen2moe.gguf"
cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1
cargo run --locked -p ramforge-cli --bin ramforge -- kv cuda-paged-status "$FORGE_TEST_MODEL" --device cuda:0 --block-tokens 3 --kv-type f16 --vram-headroom 128MiB --max-free-blocks 0 --eviction-policy evict-free-lru --json
```
