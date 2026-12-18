# R12.4 M3.4 — Real-Model Paged-KV Dtype, Block-Geometry and Operational Boundary Hardening

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **implemented and automatically validated for the documented scope**.
Manual validation: **NOT TESTED** (all hardware results below are automated
RTX 3050 runs).

## 1. Mission start, baseline and scope

- Starting RAMforge `main`: `2402ae85d0ba834bf7e38e4653b54151b7d0793b`
  (clean worktree matching GitHub `main`).
- Implementation commits: `0fa695f` (checked dtype/geometry/capacity/admission
  diagnostics and CLI) and `e769365` (real-model dtype/geometry/capacity
  tests).
- forgeCORE dependency pin unchanged:
  `52dd15a949915c27042aa3f603487ee4bf8dffba` (R14 ownership extension; safe
  public `forge-core` APIs only; no path override, `[patch]`, `forge-sys`,
  llama.cpp/ggml or CUDA FFI in RAMforge). No forgeCORE/Studio/root Forge files
  or dependency pins were modified.
- Native baseline: `native-r1211` (llama.cpp/ggml `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`, unchanged 12-patch/29-file
  series; CPU `libllama.so.0.5.0` SHA-256
  `2ecd6269c94a5b8441b59818e39697a407551998fd292bf577dd959208e65a1b`;
  CUDA `libggml-cuda.so.0.25.1` SHA-256
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`).
- Hardware: NVIDIA GeForce RTX 3050 Laptop GPU, CUDA device 0 (4 GiB class;
  read-only discovery reports 3,974,103,040 total bytes and does not report
  initialized current-free bytes; runtime-open observed free memory remains the
  live ledger input).
- Hub tracking: issue #8
  (`https://github.com/NeonMC23/RAMforge/issues/8`) and Project item
  `PVTI_lAHOBCifs84BwXpczhS5EL8` (`Forge Ecosystem — Engineering Hub`, Project
  `6`), Roadmap Milestone `R12.4 M3.4`.

Scope audit found that M3/M3.1/M3.2/M3.3 already provided synchronous R14
copy/fork/COW, COW-aware admission, lifecycle and compatibility diagnostics for
Qwen2.5-1.5B F16, SmolLM2-135M F16 and the tiny qwen2moe fixture across
F32/F16/BF16. M3.4 therefore hardened actual gaps without rewriting M3:

1. Real-model execution coverage for F32/F16/BF16 on both large-enough local
   standard-attention models (`qwen2` Qwen2.5-1.5B and `llama` SmolLM2-135M),
   preserving the qwen2moe fixture evidence.
2. Checked block/capacity arithmetic in the manager and admission boundary,
   explicit manager K/V dtype agreement, partial-final-block and context-boundary
   validation, and clean allocation-failure rollback.
3. Geometry-aware conservative capacity diagnostics (dtype/block bytes/context
   blocks/effective-ledger blocks/geometry fit and known-free vs unknown-free
   information) and bounded geometry fields on live admission decisions.
4. No bypass, speculative compatibility support, native reimplementation,
   host-staged fallback or new dependency surface.

Deferred as required: Dynamic Expert Execution, async/overlapped execution,
new native async COW/D2D or fault-injection APIs, in-flight kernel cancellation,
host-staged fallback, quantized KV, MLA/SWA/PLE/heterogeneous attention,
mixed CPU/CUDA placement, performance optimization/claims and Studio changes.

## 2. Implementation delivered

### 2.1 Dtype and checked paged-KV geometry (`cuda_paged_kv.rs`)

- Added `paged_kv_block_count_for_tokens(tokens, block_tokens)` as the shared
  checked non-zero-block-token ceiling division; returns `None` on zero block
  size or `tokens + block_tokens - 1` overflow instead of truncating/wrapping.
- Added checked sequence-table capacity derivation
  `paged_kv_capacity_tokens_for_blocks`; manager `create_sequence`,
  `bind_new_sequence`, `ensure_sequence_capacity` and table-capacity updates now
  use checked arithmetic and reject overflow explicitly.
- `CudaPagedKvManager::new` now rejects mismatched K/V layout dtypes directly
  (`Unsupported: requires equal K/V dtypes`) in addition to config validation;
  supported model-level layout dtypes remain F32/F16/BF16 only and quantized
  dtypes stay rejected before native use.
- `ensure_sequence_capacity` now validates the computed requested block count
  and planned capacity before native binding and rejects inconsistent overflow
  rather than saturating.

### 2.2 Live admission geometry hardening (`gpu_admission.rs`)

- Admission uses the same checked block-count helper.
- Decode admission validates managed sequence consistency
  (`committed_tokens <= capacity_tokens`, non-zero blocks and block count
  sufficient for committed tokens) and rejects inconsistent geometry with
  `ManagedStateInconsistent` before planning writes.
- Added additive serde-default geometry fields on `GpuAdmissionDecision` and
  `GpuAdmissionRejection`: `block_tokens`, `block_bytes`, `context_per_sequence`.
  Existing fields and rejection codes are preserved; boundary revalidation at
  manager/budget remains authoritative.
- Partial final block behavior is explicit: writing into a shared partial block
  requires COW; crossing a full-block boundary into a new logical page does not
  COW the previous full block; larger block geometry increases per-block byte
  demand and is rejected by capacity/admission when it no longer fits.

### 2.3 Geometry-aware conservative capacity diagnostics (`gpu_operational.rs`, CLI)

- Added `CudaPagedKvCapacityInformation`:
  `device_total_and_free_known`, `device_total_known_free_unknown`,
  `device_unavailable`.
- Added `CudaPagedKvCapacityCode::VramLedgerInsufficientForContextGeometry`
  (`vram_ledger_insufficient_for_context_geometry`).
- Extended `CudaPagedKvCapacityAssessment` additively with:
  `capacity_information`, `kv_type_k`, `kv_type_v`, `block_tokens`,
  `block_bytes`, `context_max_tokens`, `blocks_required_for_context_max`,
  `effective_ledger_blocks`, `geometry_fits_effective_ledger`.
- Existing `assess_cuda_paged_kv_capacity` signature is preserved; new
  `assess_cuda_paged_kv_capacity_with_geometry` accepts optional validated
  block bytes/context metadata. Read-only readiness inspection passes model
  layout and GGUF context max without initializing a runtime.
- Conservative semantics are preserved: artifact bytes remain a weight-storage
  lower bound only; unknown read-only free memory remains `None` (not zero or
  unlimited), effective ledger/geometry fit is `None` when unknown, and no
  runtime allocations are claimed.
- CLI `kv cuda-paged-status` JSON includes the new fields automatically and the
  human output prints capacity information, dtype pair, block geometry,
  required context blocks, ledger blocks and geometry fit while retaining
  existing fields.

### 2.4 No behavior bypass

Compatibility corrections only classify/reject before unsafe execution or
report read-only capacity facts; no raw native call, host-staged COW fallback,
weakened assertion, skipped failure, new dependency, model download or pin
change was introduced.

## 3. Stable acceptance identifiers

| ID | Acceptance criterion | Result |
|---|---|---|
| **M3.4-A** Real-model dtype coverage | Validate F16/F32/BF16 through actual GPU execution where supported; verify config/allocation/sequence/execution/cleanup agreement and failed/unsupported dtype behavior. | **Verified**: Qwen2.5-1.5B and SmolLM2-135M each executed F16/F32/BF16 full fork/COW/lifecycle with exact layout bytes/accounting and parity tolerances; qwen2moe fixture F32/F16/BF16 preserved; mismatched/quantized/zero configs rejected safely. |
| **M3.4-B** Block/context/partial geometry | Validate smallest/default/larger block sizes, context boundaries, partial final blocks, overflow safety and physical demand changes. | **Verified**: real SmolLM2 block_tokens 1/3/8, exact boundary/partial chunks, fork COW at partial block, context+1 rejection and context boundary acceptance, exact block/capacity accounting; checked overflow unit tests. |
| **M3.4-C** Capacity/allocation recovery | Validate capacity information known/unknown/unavailable, geometry demand, preflight rejection, partial allocation rollback and clean recovery. | **Verified**: exact and one-byte-short budgets, larger-block budget rejection, read-only geometry ledger code, unknown-free distinction, direct partial-allocation rollback zero residue, mismatched manager rejection. |
| **M3.4-D** Bounded live diagnostics | Add useful dtype/geometry/capacity/availability fields without breaking existing JSON/fields. | **Verified**: additive `capacity_assessment` fields, `CudaPagedKvCapacityInformation`, live admission geometry fields, CLI JSON/human tests and representative output. |
| **M3.4-E** Bounded scope/cleanup | Preserve M3.1–M3.3 guarantees, zero-residue cleanup and authoritative forgeCORE ownership. | **Verified** by all preserved suites and no pin/forgeCORE/native edits. |
| **M3.4-V** Regressions | Workspace serial/parallel, M3.4/M3.3/M3.2/M3/M1-M2, CLI, R11.6 and R11.7 remain green. | **Verified** (§5). |

## 4. Dtype, geometry, capacity and diagnostics evidence

### 4.1 Supported vs unsupported dtype matrix

| Dtype/config | Status | Validation level and evidence |
|---|---|---|
| F16 equal K/V | **supported** | Real RTX 3050 fork/COW/lifecycle on Qwen2.5-1.5B (block bytes 86,016) and SmolLM2 (69,120), standalone parity <=1e-3; qwen2moe fixture preserved |
| F32 equal K/V | **supported** | Real RTX 3050 fork/COW/lifecycle on both models (block bytes 172,032 / 138,240), parity <=1e-3; fixture preserved |
| BF16 equal K/V | **supported** | Real RTX 3050 fork/COW/lifecycle on both models (block bytes 86,016 / 69,120), reduced-precision parity <=5e-3; fixture preserved |
| K != V (any mismatch) | **rejected** | `CudaPagedKvConfig::validate`/`layout_for_model`/direct manager reject with typed equal-dtype error |
| Q8_0/Q5_1/Q5_0/Q4_1/Q4_0 | **rejected** | Config/layout/manager/CLI reject quantized KV before runtime init/native use |
| block_tokens=0 or overflowing geometry | **rejected** | Config/layout/admission/manager checked reject; no silent rounding/wrap |

### 4.2 Real-model execution matrix

| Local model (arch) | Dtype coverage on RTX 3050 | Execution level | How validated in M3.4 |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_0 (`qwen2`) | F16, F32, BF16 | **GPU paged-KV + full-sequence multi-variant fork/COW/lifecycle** | New `cuda_paged_kv_m34_qwen2_real_f16_f32_bf16_fork_cow_matrix`; M3.2 4/4 preserved |
| SmolLM2-135M-Instruct Q4_K_M (`llama`) | F16, F32, BF16 | **GPU paged-KV + full-sequence fork/COW/lifecycle** | New M3.4 dtype matrix + M3.3 5/5 preserved |
| tiny-qwen2moe fixture (`qwen2moe`) | F32, F16, BF16 | **GPU paged-KV + fork/COW/lifecycle** | M3.3 regression 5/5 preserved (real fixture execution) |
| Qwen2.5-7B/32B (`qwen2`) | metadata/config only | Not loaded/executed (capacity-insufficient on 4 GiB-class device) | M3.3 metadata readiness preserved |
| DeepSeek V2 Lite/GPT-NeoX/LFM3/Idol | metadata/config rejections only | Not loaded/executed | M3.3 metadata readiness preserved |

For each M3.4 dtype case the test asserts exact layout dtype and block bytes,
COW destination/ownership transitions, budget delta for new logical blocks plus
COW copies, shared/private counts matching native shared observations,
divergence between distinct continuations, finish ordering and complete
zero-residue cleanup. The same-kernel standalone paged baseline matches the
fork/COW path within the stated tolerance. Raw test output is in
`results/m34_rtx3050_tests.log`; matrix in `results/m34_dtype_geometry_matrix.log`.

### 4.3 Block/context/partial final block matrix

Real SmolLM2 F16, requested context 64 with effective native per-sequence
context 256 (documented native context rounding; reported by effective status
and admission geometry):

| block_tokens | block_bytes | Context-boundary blocks | COW copied on fork write into partial block | Exact boundary/partial/cross-boundary chunks | Result |
|---:|---:|---:|---:|---|---|
| 1 | 23,040 | 256 | 0 (no partial block; new block allocated) | Yes | Preflight/decode exact blocks/capacity; source table unchanged; context+1 rejected; context accepted; cleanup zero |
| 3 | 69,120 | 86 | 1 | Yes | Same; exact COW block/bytes/budget/ownership; cleanup zero |
| 8 | 184,320 | 32 | 1 | Yes | Same; larger block bytes; cleanup zero |

The context-limit preflight is rejected with `ServiceError::Configuration` for
`context+1` before allocation/mutation; the exact context boundary creates the
expected `ceil(context / block_tokens)` blocks and capacity multiple and cleans
up cleanly. Decode past the context boundary is rejected by admission with
`ContextLimitExceeded` while preserving committed tokens and ledger usage
(capacity test).

### 4.4 Capacity / allocation failure-recovery evidence

Real SmolLM2 F16, effective context 256:

- **Exact budget:** block_tokens 64, 4 blocks × 1,474,560 B = 5,898,240 B.
  Preflight accepted with exact block geometry and required bytes; begin created
  4 blocks/capacity 256; decode kept budget exact; over-context decode was
  rejected with `ContextLimitExceeded` and geometry fields; committed tokens
  preserved; cleanup zero.
- **One byte short:** budget 5,898,239 B. Preflight and begin rejected with
  `BudgetInsufficient` before allocation; snapshot stayed empty/used 0/
  consistent. A smaller 3-block (192-token) sequence was then accepted and
  cleaned up, proving recovery from capacity rejection.
- **Larger block demand:** block_tokens 512 produces 11,796,480-byte blocks;
  with 5,898,240 B ledger preflight/begin reject `BudgetInsufficient`.
  Read-only capacity assessment reports
  `vram_ledger_insufficient_for_context_geometry`, block_bytes 11,796,480,
  context_max 8192, required 16 blocks, ledger blocks 0, geometry_fits false,
  information `device_total_known_free_unknown`.
- **Partial allocation rollback:** direct manager with 1-block budget
  (92,160 B for block_tokens 4) and `allocate_blocks(2)` fails `Budget` on the
  second allocation and rolls the first back: blocks 0, sequences 0, used 0,
  reserved 0, consistency ok, cleanup complete, runtime owned/inflight zero.
- **Manager dtype safety:** direct manager construction with mismatched F16/BF16
  layout is rejected `Unsupported` before allocation.

### 4.5 Diagnostic changes and representative output

Additive types/fields:

- `CudaPagedKvCapacityInformation` (known/unknown/unavailable free memory)
- `CudaPagedKvCapacityCode::VramLedgerInsufficientForContextGeometry`
- `CudaPagedKvCapacityAssessment` geometry/dtype/information fields
- `GpuAdmissionDecision`/`GpuAdmissionRejection` geometry fields

Representative read-only CLI status (Qwen2.5-1.5B, block_tokens 3):

```text
f16: layout F16 block_bytes=86016; required_context_blocks=10923;
     capacity=sufficient_artifact_lower_bound;
     information=device_total_known_free_unknown; device_total=3974103040; free=null
f32: layout F32 block_bytes=172032; same required blocks/capacity/information
bf16: layout BF16 block_bytes=86016; same required blocks/capacity/information
```

Representative geometry-ledger boundary (SmolLM2, block_tokens 512, effective
ledger 5,898,240 B):

```text
capacity code=vram_ledger_insufficient_for_context_geometry
block_bytes=11796480 context_max=8192 required_context_blocks=16
ledger_blocks=0 geometry_fits_ledger=false
information=device_total_known_free_unknown
detail="effective paged-KV ledger capacity 5898240 bytes holds at most 0
block(s) of 11796480 bytes each, but context_max 8192 with block_tokens 512
needs 16 block(s) for one full-context sequence (dtype f16/f16) ..."
```

## 5. Validation results and commands

Environment: forgeCORE R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`,
`native-r1211`, RTX 3050 Laptop GPU, local Qwen2.5-1.5B Q4_0, local
SmolLM2-135M Q4_K_M, local tiny-qwen2moe fixture, local DeepSeek-Coder-V2-Lite
for preserved R11.7 CPU test; no downloads.

| Command / suite | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0; pre-existing warnings only |
| `cargo clippy --workspace --all-targets --locked` | exit 0; no new M3.4 warnings; pre-existing workspace warnings remain |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1,263 passed, 0 failed, 128 ignored** (37 suites) |
| `cargo test --workspace --locked --lib --tests` | **1,263 passed, 0 failed, 128 ignored** (37 suites) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m34_real --locked -- --ignored --nocapture --test-threads=1` | **4 passed, 0 failed** (18.38 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m33_real --locked -- --ignored --nocapture --test-threads=1` | **5 passed, 0 failed** (5.76 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m32_real --locked -- --ignored --nocapture --test-threads=1` | **4 passed, 0 failed** (12.95 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- --ignored --nocapture --test-threads=1` | **6 passed, 0 failed** (5.43 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1` | **13 passed, 0 failed** (21.27 s; tiny fixture executed) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --nocapture` | **2 passed, 0 failed, 1 ignored** (0.25 s) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (0.45 s) |
| `cargo test -p ramforge-runtime --test native_kv_state_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed, 0 failed** (7.52 s; split logit diff `0e0`, state 115432 B) |
| `cargo test -p ramforge-runtime --test native_streaming_execution_real --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (26.50 s; output `[8913]`, budget `291117788 → 0`) |

Records: `results/m34_rtx3050_tests.log`,
`results/m34_cpu_tests_summary.log`, `results/m34_dtype_geometry_matrix.log`.

## 6. Limitations, untested cases and explicit non-claims

- Real M3.4 execution is limited to Qwen2.5-1.5B Q4_0, SmolLM2-135M Q4_K_M and
  the tiny qwen2moe fixture on this RTX 3050 / pinned R14 / native-r1211.
  Qwen2.5-7B/32B remain metadata/config only on this 4 GiB-class device; no
  execution/performance claim for them. DeepSeek V2 Lite/GPT-NeoX/LFM3/Idol
  remain metadata/config rejections only.
- No quantized KV, MLA/SWA/PLE/multi-position attention, heterogeneous layer
  geometry, mixed CPU/CUDA paged placement, async/overlapped COW scheduling,
  in-flight kernel cancellation, hardware asynchronous D2D failure or native
  `Failed` release-completion injection, host-staged fallback, or performance
  claim. Hardware failure-injection gaps are not fabricated.
- Capacity assessment remains a read-only artifact-size lower bound plus
  explicit ledger-vs-context-geometry check; native model/context/compute VRAM
  and upload/alignment overhead stay outside `DeviceMemoryBudget`.
- Context length is requested-before-rounding; native effective per-sequence
  context is reported and tested, not assumed equal to the requested value.
- Manual validation: **NOT TESTED**.

## 7. Strategic handoff after M3.4 — Dynamic Expert Execution recommendation

**Recommended next milestone (PROPOSED, not started by M3.4): R12.4 M4 —
Dynamic Expert Execution Integration** using existing pinned forgeCORE R14
public APIs before requesting any new native contract.

Evidence from the pinned R14 source and RAMforge code/docs:

- **What RAMforge can currently load, bind and consume:**
  - Safe `forge-core` model/context load, routing observations and CPU/GPU
    execution (paged KV M3.4 separately for standard `llama`/`qwen2`/`qwen2moe`).
  - Expert metadata via `Model::expert_info()`/`expert_tensors()` and native
    routing observations.
  - R11.2 `ExpertCacheManager` + R11.3 async weight runtime over GGUF/host RAM,
    wired through `ExpertBoundaryBridge` (`ExpertDemandHandler`) and
    `InferenceService`.
  - R11.4 static host-slab placement via `Context::bind_expert_slices` (CPU,
    unrepacked, routed `*_exps` only). R11.7 real DeepSeek-Coder-V2-Lite CPU
    evidence proves selected statically bound slices are consumed by native
    `MUL_MAT_ID` (`consume_count > 0`, 6/6 bindings, output parity) and clean
    teardown; M3.3/M3.4 preserve those regression suites.
- **Does the native engine currently consume dynamically loaded experts during
  inference?** For RAMforge's existing path, **no** for demand-loaded cache
  contents: the classic demand callback observes actual top-k and drives cache
  windows/residency/pinning, but unless the caller pre-binds selected experts
  before decode, unbound live demand falls back to native model storage.
  Native consumption proof exists only for the pre-decode static host-slab
  bindings. The pinned R14 public API already contains newer external
  consumption mechanisms that RAMforge has not yet adapted:
  - R11.8 CPU callback-scoped `StreamingExpertHandler`/`StreamingExecution`
    (`streaming_register_expert_buffer`, `streaming_bind_expert_resource`,
    `streaming_unbind_resource`, `streaming_unregister_resource`) for
    demand-time external host resources with `copied_bytes=0`/native
    consumption (forgeCORE evidence validates CPU dynamic experts on
    `tiny-qwen2moe` and real DeepSeek; GPU placement explicitly unsupported on
    that CPU contract).
  - R12.3 CUDA external-expert streaming via `GpuExpertStreaming` and
    model-level `Context::{gpu_expert_streaming_open, gpu_expert_register_buffer,
    gpu_expert_bind_group, gpu_expert_unbind_group, gpu_expert_release_buffer*,
    gpu_expert_resources, gpu_expert_state, gpu_expert_bound_ids}` over R12.0
    external device buffers, consumed directly by native CUDA `MUL_MAT_ID`
    (forgeCORE proof is F32 tiny-qwen2moe; quantized/F16/BF16 are metadata-only).
- **What is missing between static binding and genuine dynamic execution:**
  1. RAMforge adapter/service integration for R11.8 callback-scoped host
     external experts (no API adapter currently in `forgecore.rs` / service /
     CLI) so demand-selected slices are registered/bound during the actual
     demand window and consumed by native `MUL_MAT_ID` without pre-decode
     static selection, with explicit generation/rollback/cleanup and captured
     logits/consumption evidence.
  2. RAMforge GPU resource-owner integration for R12.3 GPU external experts:
     device buffer ownership/upload via `GpuRuntime`/`GpuBuffer` and a
     RAMforge `DeviceMemoryBudget` ledger, bind/replace/unbind lifecycle,
     deferred-release completion handling, and verification that native
     `MUL_MAT_ID` consumes external device pointers (`copied_bytes=0`,
     `consume_count>0`, in-place overwrite changes logits, zero residue).
  3. A failure/fallback policy for unavailable/unloaded experts and multi-step
     selection policy. R12.3 model-level binding currently supports explicit
     replacement before/between quiescent steps (requires sole/in-flight gate
     conditions); genuine **CUDA callback-scoped demand-time binding with
     asynchronous device upload/completion/rollback** does not exist in the
     public pinned R14 API and would need a separate forgeCORE-owned contract.
     Likewise, real full-GPU local MoE model validation is constrained by local
     artifacts: DeepSeek V2 Lite is 10.36 GB with MLA (rejected by paged-KV);
     Qwen2.5-1.5B/SmolLM2 are dense; tiny-qwen2moe is the fitting fixture and
     R12.3 hardware proof is F32-only.
- **Existing pinned R14 APIs that can support the next step:**
  CPU/R11.8 `StreamingExpertHandler`, `StreamingExecution`, `StreamingHostBuffer`,
  `Context::set_streaming_expert_demand_handler`/`streaming_register_expert_buffer`/
  `streaming_bind_expert_resource`/`streaming_unbind_resource`/
  `streaming_unregister_resource`/`streaming_resources`/`streaming_state`;
  GPU/R12.3 `GpuExpertBufferDescriptor`, `Context::gpu_expert_*`, `GpuRuntime`
  buffers/views/streams/transfers, shared native streaming observations and
  deferred release completion. R11.4 classic `bind_expert_slices` remains for
  preserved CPU static tests.
- **Capabilities requiring a separate forgeCORE-owned contract:** CUDA
  callback-scoped dynamic expert binding/upload during model decode with
  explicit event/fence completion, cancellation and rollback; asynchronous
  overlap/prefetch with proven consumption; quantized/F16/BF16 CUDA expert
  hardware validation/contract guarantees beyond the current F32 tiny proof;
  any combined real MLA+paged-KV or mixed CPU/CUDA expert execution beyond the
  documented rejects. No new contract is requested by M3.4.
- **Smallest useful, verifiable next milestone:** implement **R12.4 M4 —
  Dynamic Expert Execution Integration** in two bounded phases:
  1. **R11.8 host dynamic path (CPU, real model):** adapt `StreamingExpertHandler`
     callback-scoped external host resources in RAMforge's expert bridge using
     existing `ExpertCacheManager`/async runtime; run real DeepSeek-Coder-V2-Lite
     CPU decode with actual routed demand, prove native `MUL_MAT_ID` consumes
     demand-selected slices (`copied_bytes=0`, `consume_count>0`, in-place
     zero/overwrite changes logits, baseline parity, failure/cancel/cleanup,
     no static pre-binding) while preserving static fallback tests.
  2. **R12.3 CUDA external expert path (RTX 3050, tiny-qwen2moe F32):** adapt
     model-level `Context::gpu_expert_*` with RAMforge-owned device buffers and
     `DeviceMemoryBudget` accounting; prove real CUDA execution, native
     consumption, parity, replace/unbind/release completion, overwrite proof
     and zero-residue cleanup. Label binding selection explicitly as
     externally bound (not callback-scoped GPU demand); do not claim quantized
     GPU expert execution or overlap/performance.
  This produces genuine dynamically consumed expert execution on the existing
  pinned APIs without silently expanding native ownership. A later forgeCORE
  handoff remains available if demand-time CUDA binding/async overlap is wanted.

M3.4 itself stops at paged-KV consolidation and does not implement any part of
Dynamic Expert Execution, async/overlapped execution or the proposed M4.
