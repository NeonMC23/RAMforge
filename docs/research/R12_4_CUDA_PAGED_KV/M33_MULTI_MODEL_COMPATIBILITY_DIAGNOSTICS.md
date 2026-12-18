# R12.4 M3.3 — Multi-Model GPU paged-KV compatibility and operational diagnostics

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.

Status: **implemented and automatically validated for the documented scope**.
Manual validation: **NOT TESTED** (all hardware results below are automated
RTX 3050 runs; no interactive manual run was performed or requested).

## 1. Mission start and audit

- Starting RAMforge `main`: `188f5da63c91f063c36f4f59a4676ab3d6c2bf04`
  (clean checkout matching GitHub).
- forgeCORE dependency pin unchanged:
  `52dd15a949915c27042aa3f603487ee4bf8dffba` (R14 ownership extension; safe
  public `forge-core` APIs only, no path override, `[patch]`, `forge-sys`,
  llama.cpp/ggml or CUDA FFI in RAMforge).
- Native baseline: `native-r1211` (llama.cpp/ggml `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`, unchanged 12-patch/29-file
  series; CPU `libllama.so.0.5.0` SHA-256
  `2ecd6269c94a5b8441b59818e39697a407551998fd292bf577dd959208e65a1b`;
  CUDA `libggml-cuda.so.0.25.1` SHA-256
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`).
- Hardware: NVIDIA GeForce RTX 3050 Laptop GPU, CUDA device 0 (4 GiB class;
  read-only discovery reports 3,974,103,040 total bytes and does not report
  initialized current-free bytes; runtime-open observed memory is used by the
  live `DeviceMemoryBudget` path).
- Hub mission start recorded as issue #7 and Project item
  `PVTI_lAHOBCifs84BwXpczhS4nPI` (`In Progress`, Repository Scope `RAMforge`,
  Workstream `GPU`, Priority `High`, Work Type `Feature`, Owner `RAMforge`,
  Roadmap Milestone `R12.4 M3.3`).

Audit findings:

1. M3/M3.1/M3.2 already provide the R14 copy/fork/COW manager mechanics,
   automatic pre-write COW, COW-aware admission, M3.2 full-sequence multi-fork
   behavior and lifecycle. These were preserved and validated, not reimplemented.
2. Compatibility policy had real gaps:
   - `validate_model_preflight` preferred plan metadata over authoritative
     GGUF `general.architecture`; a stale plan could bypass the architecture
     check, and plan geometry was not checked against GGUF metadata.
   - Loaded native metadata was not rechecked against the plan geometry before
     opening/using the paged-KV attachment.
   - Attention-feature rejection checked only a small key list and ignored
     effective values: it missed `attention.kv_lora_rank`, soft-capping/ALiBi
     metadata, array-valued/heterogeneous layer geometry, explicit nonstandard
     `attention.key_length`/`value_length`, and incomplete geometry/context
     metadata. Some supported-architecture metadata could therefore fail later
     or be misclassified as generic native errors.
   - Read-only status returned only a flat capability/reason string. It did
     not expose structured failure classification or a bounded capacity
     assessment; a 7B/32B model on a 4 GiB device could show
     `model_configuration=supported` with no explicit device-capacity boundary.
3. Real-device compatibility evidence covered only Qwen2.5-1.5B Q4_0 F16
   (`qwen2`). No second supported model family (`llama` or `qwen2moe`) had
   full-sequence fork/COW/lifecycle evidence, and no matrix distinguished
   metadata/config support from actual device capacity or execution.

## 2. Implementation changes

### 2.1 Compatibility and model/plan binding corrections

- Added `diagnose_model_compatibility(gguf, plan_architecture, config)` and
  refactored `validate_model_preflight` around shared evaluation:
  - GGUF `general.architecture` is authoritative; missing metadata fails with
    `ModelMetadataUnavailable`.
  - Plan architecture and plan geometry (`layer_count`, `head_count`,
    `head_count_kv`, `embedding_length`, `context_max`) must match GGUF
    metadata, otherwise `ModelMetadataMismatch`/invalid configuration.
  - Effective GGUF attention features are detected with value/array awareness
    and classified as unsupported layout:
    `mla` (`attention.key_length_mla`, `attention.value_length_mla`,
    `attention.kv_lora_rank`), `sliding_window`/pattern, `ple`,
    `logit_softcapping`, `alibi`, heterogeneous per-layer geometry arrays, and
    explicit nonstandard K/V head dimensions. Zero-valued softcap/ALiBi keys
    do not select an unsupported layout.
  - Missing/zero/overflowing geometry, head divisibility, invalid embedding
    divisibility, unsupported head dimension (`>256`), and layout byte overflow
    are rejected with dedicated diagnostic codes before load/session open.
- Added `validate_model_metadata_binding`: after native model load, the
  service verifies loaded `layer_count`/`head_count`/`kv_head_count`/
  `embedding_length`/`context_length` against the runtime plan before
  layout validation/paged attachment use.
- Improved session-open configuration handling: when no explicit VRAM budget
  is set, configured `vram_headroom_bytes` above observed effective device
  capacity now returns a specific `Configuration` diagnostic for the headroom,
  with initialization failure recorded and runtime shutdown rollback verified
  by test.

### 2.2 Structured bounded diagnostics

New additive, backward-compatible types:

- `CudaPagedKvCompatibilityCode`: `supported`, `invalid_block_configuration`,
  `invalid_vram_configuration`, `unsupported_kv_dtype`,
  `model_metadata_unavailable`, `model_metadata_mismatch`,
  `unsupported_architecture`, `unsupported_attention_layout`,
  `missing_geometry_metadata`, `invalid_head_geometry`,
  `unsupported_head_dimension`, `invalid_layout`.
- `CudaPagedKvCompatibilityDiagnostic`: schema version, code, observed
  architecture, plan architecture, bounded supported-architecture list,
  bounded detected-feature tags, block/KV config and detail string.
- `CudaPagedKvCapacityCode` and `CudaPagedKvCapacityAssessment`: conservative
  read-only artifact-lower-bound vs selected-device total/current-free check,
  configured budget/headroom/effective ledger capacity, schema version and
  detail. Model artifact bytes are explicitly only a weight-storage lower
  bound; zero free bytes reported by read-only discovery are treated as
  unknown, not as a fabricated zero-capacity verdict. No runtime is initialized
  or allocated by this assessment.
- `CudaPagedKvReadinessReport` now includes optional
  `model_configuration_diagnostic` and `capacity_assessment` (serde-defaulted
  additive fields). Existing `model_configuration_capability`,
  `model_configuration_reason`, layout and admission fields remain present.
- CLI `kv cuda-paged-status` prints the structured diagnostic feature tags and
  capacity code in human output and includes both objects in JSON. JSON field
  additions are backward compatible.
- Existing typed errors (`InvalidConfiguration`, `Unsupported`, `InvalidLayout`)
  and service error mapping remain intact.

### 2.3 No behavior bypass

All compatibility checks only classify/reject before unsafe execution; no
host-staged COW fallback, speculative architecture alias, raw native call,
direct dependency or relaxed paged-KV contract was introduced.

## 3. Stable identifiers and acceptance criteria

| ID | Acceptance criterion | Result |
|---|---|---|
| **M3.3-A** Multi-family matrix | Inspect a meaningful set of distinct local model families and classify metadata/config compatibility, capacity and execution level without overclaiming. | **Verified**: 9 GGUF artifacts across `qwen2` (1.5B/7B/32B), `llama` (SmolLM2-135M), `qwen2moe` (fixture), `deepseek2`, `gptneox`, `lfm3`, `idol` inspected via structured readiness output. |
| **M3.3-B** Additional compatible families execute | At least one additional real supported family executes full-sequence GPU paged-KV fork/COW/lifecycle; qwen2moe fixture exercises fork/COW across supported KV dtypes. | **Verified**: SmolLM2-135M (`llama`) multi-token/multi-fork COW/isolation/lifecycle on RTX 3050; tiny-qwen2moe (`qwen2moe`) fork/COW lifecycle with F32/F16/BF16 on RTX 3050; mandatory Qwen2.5-1.5B (`qwen2`) M3.2 suite remains 4/4. |
| **M3.3-C** Compatibility corrections | Fix actual RAMforge plan/model binding, metadata/feature classification, geometry/context and configuration gaps; reject stale metadata safely. | **Verified** by unit tests for plan/GGUF mismatch, GGUF feature detection, invalid geometry/dtypes/config, loaded metadata binding, and real invalid-headroom initialization rollback test. |
| **M3.3-D** Structured diagnostics | Provide bounded structured model compatibility and capacity diagnostics in readiness/CLI/JSON without breaking existing fields. | **Verified** by unit, CLI non-ignored and ignored tests, model matrix snapshot and human output check. |
| **M3.3-E** Failure and capacity boundaries | Unsupported layouts/architectures fail safely; capacity insufficiency is explicit; excessive headroom and low ledger budget fail cleanly; failure cleanup/isolation preserved. | **Verified** for metadata/config/invalid-token/low-budget/headroom paths on RTX 3050 and unit/CLI tests; no native hardware fault injection claimed. |
| **M3.3-V** M3.2 and regressions preserved | Full workspace, M3.2/M3/M1-M2 CUDA suites, CLI, R11.6 and R11.7 remain green. | **Verified** (§5). |

## 4. Model compatibility matrix

Validation levels are distinct: **metadata/config** (read-only readiness),
**load** (native model loaded), **GPU paged-KV execution** (actual decode
through CUDA paged attention), **fork/COW/lifecycle** (multi-sequence
ownership/lifecycle checks). A metadata-supported model that cannot fit the
device is not reported as executed.

| Local model/family | Architecture | Geometry (layers / heads / kv heads / embd / context max) | Artifact bytes | Readiness diagnostic | Capacity assessment on RTX 3050 | Highest executed level |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_0 | `qwen2` | 28 / 12 / 2 / 1536 / 32768 | 1,066,227,232 | `supported` | `sufficient_artifact_lower_bound` | **GPU paged-KV + fork/COW/lifecycle** (M3.2 baseline 4/4; existing M3 6/6, M1/M2 13/13) |
| SmolLM2-135M-Instruct Q4_K_M | `llama` | 30 / 9 / 3 / 576 / 8192 | 105,454,432 | `supported` | `sufficient_artifact_lower_bound` | **GPU paged-KV + full-sequence fork/COW/lifecycle** (new M3.3 1/1 test) |
| tiny-qwen2moe fixture | `qwen2moe` | 2 / 2 / 2 / 16 / 64 | 32,768 | `supported` | `sufficient_artifact_lower_bound` | **GPU paged-KV + fork/COW/lifecycle with F32/F16/BF16** (new M3.3 test) plus existing fixture lifecycle test |
| Qwen2.5-7B-Instruct Q4_K_M (2 shards) | `qwen2` | 28 / 28 / 4 / 3584 / 131072 | 4,683,073,632 | `supported` | `insufficient_device_total_for_artifact_lower_bound` | **Metadata/config only**; artifact lower bound exceeds RTX 3050 device total; not loaded/executed |
| Qwen2.5-Coder-32B-Instruct Q4_K_M | `qwen2` | 64 / 40 / 8 / 5120 / 131072 | 19,851,335,872 | `supported` | `insufficient_device_total_for_artifact_lower_bound` | **Metadata/config only**; not loaded/executed |
| DeepSeek-Coder-V2-Lite-Instruct Q4_K_M | `deepseek2` | 27 / 16 / 16 / 2048 / 163840 | 10,364,416,768 | `unsupported_architecture`; features `mla`, `nonstandard_kv_head_dimensions` | `insufficient_device_total_for_artifact_lower_bound` | **Metadata/config rejection only**; MLA/nonstandard attention unsupported by pinned native contract |
| GPT-NeoX-20B Q4_K_M | `gptneox` | 44 / 64 / absent / 6144 / 2048 | 13,135,032,320 | `unsupported_architecture`; feature `missing_kv_head_metadata` | `insufficient_device_total_for_artifact_lower_bound` | **Metadata/config rejection only** |
| LFM3-1.7B Q8_0 | `lfm3` | 24 / 16 / array / 2048 / 262144 | 1,846,238,496 | `unsupported_architecture`; features `sliding_window`, `heterogeneous_layer_geometry`, `missing_kv_head_metadata` | `sufficient_artifact_lower_bound` (artifact bound only) | **Metadata/config rejection only** |
| Idol Q8_0 0.9B | `idol` | absent | 967,253,440 | `unsupported_architecture`; features `missing_head_count_metadata`, `missing_kv_head_metadata`, `missing_geometry_metadata` | `sufficient_artifact_lower_bound` (artifact bound only) | **Metadata/config rejection only** |

Non-selected local `phonon-*` artifacts are non-GGUF/custom format and were not
treated as supported candidates; Whisper audio encoder/decoder artifacts are
outside the standard decoder attention paged-KV contract. No downloads occurred.

Additional execution notes:

- **SmolLM2-135M `llama` test** (`cuda_paged_kv_m33_llama_full_sequence_fork_cow_lifecycle`):
  committed prefix, two forks, interleaved multi-token chunks across block and
  capacity boundaries, exact per-decode COW/ownership/budget/consistency checks,
  exact same-kernel standalone paged-KV parity within `1e-3`, contiguous
  baseline adaptive bound (`2 * baseline_spread + 0.25`; top-10 overlap ≥7 for
  this small-logit-scale model), behavioral divergence > `1e-2`, finish in
  non-creation order, cleanup zero, low-budget admission rejection.
- **qwen2moe fixture test** (`cuda_paged_kv_m33_qwen2moe_fixture_fork_cow_kv_dtypes`):
  source + two forks with chunked decode and COW for each of F32/F16/BF16,
  same-kernel standalone paged baseline within `1e-3` for F32/F16 and `5e-3`
  for BF16 (BF16 rounding/nondeterminism observed on the tiny fixture),
  source finish, fork cancel, fork unload and zero-residue cleanup.
- **Failure/configuration tests**:
  `cuda_paged_kv_m33_excessive_headroom_fails_cleanly_and_recovers` verifies
  excessive `vram_headroom_bytes` fails with a specific configuration error,
  rolls back runtime initialization, records `Failed`, returns service to
  `ModelLoaded` with no attachment/budget/pool and recovers to `Shutdown`;
  `cuda_paged_kv_m33_full_sequence_cleanup_is_idempotent_after_failure` verifies
  decode failure after automatic COW isolates/cancels only the failing fork,
  preserves source + budget + consistency, unloads source and cleans up zero.
- **Readiness boundary test** (`cuda_paged_kv_m33_metadata_readiness_boundaries`)
  verified all six distinct local model families/conditions above using real
  local metadata and read-only device discovery.

## 5. Validation results

Environment: forgeCORE R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`,
`native-r1211`, RTX 3050 Laptop GPU, local Qwen2.5-1.5B Q4_0 as mandatory
regression model, local SmolLM2-135M for additional `llama` execution,
`tiny-qwen2moe` fixture, local DeepSeek/GPT-NeoX/LFM3/Idol/Qwen7B/Qwen32B
metadata artifacts, and local DeepSeek for preserved R11.7 test.

| Command / suite | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0; pre-existing warnings only |
| `cargo clippy --workspace --all-targets --locked` | exit 0; no new M3.3 warnings; pre-existing workspace warnings remain |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1260 passed, 0 failed, 124 ignored** (36 suites) |
| `cargo test --workspace --locked --lib --tests` (default parallel) | **1260 passed, 0 failed, 124 ignored** (36 suites) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m33_real --locked -- --ignored --nocapture --test-threads=1` | **5 passed, 0 failed** (6.70 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m32_real --locked -- --ignored --nocapture --test-threads=1` | **4 passed, 0 failed** (13.50 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_m3_real --locked -- --ignored --nocapture --test-threads=1` | **6 passed, 0 failed** (5.98 s) |
| `cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1` | **13 passed, 0 failed** (23.35 s; tiny fixture executed) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --nocapture` | **2 passed, 0 failed, 1 ignored** (0.20 s; added invalid KV/block config diagnostics) |
| `cargo test -p ramforge-cli --test cuda_paged_status --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (0.53 s; JSON + human structured diagnostic/capacity fields) |
| `cargo test -p ramforge-runtime --test native_kv_state_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed, 0 failed** (8.32 s; R11.6 split logit diff `0e0`) |
| `cargo test -p ramforge-runtime --test native_streaming_execution_real --locked -- --ignored --nocapture --test-threads=1` | **1 passed, 0 failed** (30.28 s; R11.7 MoE budget `291117788 → 0`) |

Records: `results/m33_rtx3050_tests.log`,
`results/m33_cpu_tests_summary.log`, and
`results/m33_model_compatibility_matrix.log`.

## 6. Limitations, explicit non-claims and boundary

- Real **GPU paged-KV execution** evidence is for three supported
  architectures: Qwen2.5-1.5B (`qwen2`, existing M3.2 baseline),
  SmolLM2-135M (`llama`), and the tiny `qwen2moe` fixture across F32/F16/BF16.
  Qwen2.5-7B/32B are metadata/config assessments only (not loaded/executed)
  because the artifact lower bound exceeds the 4 GiB-class device total; no
  claim is made for their runtime behavior on larger hardware.
- DeepSeek V2 Lite (`deepseek2`/MLA), GPT-NeoX (`gptneox`), LFM3 (`lfm3` with
  sliding-window/heterogeneous heads) and Idol (incomplete/unknown geometry)
  are rejected before load; no paged-KV execution claim is made for them.
- COW remains synchronous/transactional with targeted waits; no async COW
  commit scheduling, in-flight kernel cancellation, host-staged fallback,
  quantized KV, MLA/SWA/PLE/multi-position attention, mixed CPU/CUDA placement,
  `Send + Sync` handle claim or performance claim is added.
- Hardware asynchronous D2D failure and native `Failed` release-completion
  injection remain unavailable through public forgeCORE R14 APIs; they are not
  fabricated. The invalid-token failure-after-COW path, low-budget admission,
  invalid config and headroom initialization rollback paths are tested.
- Native model/context/compute VRAM remains outside `DeviceMemoryBudget`; the
  capacity assessment is a read-only artifact-size lower bound, not a native
  allocation estimate or execution guarantee.
- **Manual validation: NOT TESTED.** No forgeCORE, Studio, root Forge or pin
  changes; the forgeCORE public documentation-only commits observed at
  `c35f08b` leave public code contract baseline at `52dd15a`.
