# N2-R — Bounded CPU execution foundations (2026-12-22)

**Campaign:** `N2-R-BOUNDED-CPU-EXECUTION-FOUNDATIONS` (RAMforge repository only)
**Status:** **RAMforge implementation and tests complete for bounded CPU foundations**; NemoChonk execution, provider/native pin advancement and N3 first inference remain **NOT AUTHORIZED / NOT STARTED**
**Starting baseline:** RAMforge `main` `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` (N2 final; clean)
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; pinned native upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 changed files
**Provider/public observation:** forgeCORE `main` `2670523f4c72dafb60a38a6fcddb3e776192b79a` at N2-R closeout (N2 audit docs; code baseline `635cc40`, 14/29 native series; not adopted); N2-I provider-readiness brief forgeCORE issue #10 / Project item `PVTI_lAHOBCifs84BwXpczhT3NdQ` was open at N2-R closeout and **completed 2026-12-22** (`3b9632a`; see §9 N2-I addendum and `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`)
**Related evidence:** N2 report `docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md`; N1 report `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md`
**Manual validation:** **NOT TESTED**

**Scope non-claims:** no forgeCORE/llama.cpp/ggml/provider pin/native patch changes; no model artifact load, context creation, tokenizer execution, inference/decode or full-model test; no NemoChonk execution or native compatibility claim; no tokenizer-parity claim; no hardware-validation or performance claim. Tests use pure functions and a metadata-only synthetic fixture; synthetic fixtures are not execution validation. Manual validation remains **NOT TESTED**.

---

## 1. Outcome

RAMforge now has an explicit, fail-closed **bounded CPU execution contract** that can progress without assuming unavailable native NemoChonk support:

1. **Bounded CPU admission and accounting** (`bounded_cpu` module): separates file-backed model mapping bytes from anonymous host requirements; includes compute/runtime estimates, KV/non-KV state representation, policy safety headroom, OS `MemAvailable`, cgroup limit/current headroom and diagnostic swap observation; rejects unknown required resources or insufficient/tight capacity with typed rejection codes.
2. **Explicit file-backed residency contract**: `RuntimePlan::resolve_bounded_cpu` enforces CPU-only, `mmap-no-prefetch`, CPU repacking disabled, one sequence, and no KQV/op offload; `RuntimePlan::validate` rejects unsupported load-mode strings; `InferenceService` validates/maps load modes explicitly and verifies after load that native tensor storage reports all model tensors host-resident and file-backed.
3. **Service lifecycle enforcement**: pre-load admission occurs before tokenizer/native model allocation; admission is re-evaluated before context creation; post-context host context+compute bytes are compared with the admitted anonymous allowance; bounded failures clean up rather than leaving a model/context allocated. `unload` clears bounded state while retaining the attached policy for a later attempt.
4. **Explicit token-ID input path**: `InferenceService::generate_from_tokens` / `TokenGenerationOptions` decodes explicit prompt token IDs with vocabulary-bound validation instead of text tokenization, and the JSON-lines service accepts an additive `prompt_tokens` field. This does not assert tokenizer parity; text output decoding still uses the loaded RAMforge tokenizer decoder.
5. **CLI route**: `ramforge serve --bounded-cpu` builds the bounded plan and attaches the default bounded policy, with incompatible GPU/staging/multi-sequence flag rejection before load.
6. **Verification**: 12 new tests (6 bounded-CPU unit tests, 4 synthetic-fixture integration tests, 2 service/protocol unit tests); full workspace **1,303 passed / 0 failed / 138 ignored** across 44 targets; no real-model load/inference.

RAMforge-owned capabilities can now advance independently of N2-I; actual NemoChonk bounded execution still depends on provider/native pin advancement and native state/tokenizer facts (see §8).

---

## 2. Confirmed RAMforge-side gaps before implementation

Inspected at starting baseline `c814d4f`; no code was changed before inspection.

| Gap | Evidence in current tree | Consequence |
|---|---|---|
| No enforced bounded CPU contract | `RuntimePlan::resolve*` accepted arbitrary `load_mode` strings; `InferenceService::load` only special-cased `"mmap-no-prefetch"` and left all other strings on default `Mmap`; no CPU-only/no-repack/no-prefetch contract type | A caller could request mmap/no-prefetch/repack semantics that were not actually enforced or truthfully mapped; bounded CPU could silently use prefetch/repack |
| No runtime host-memory admission gate | `InferenceService::load` loaded the native model without checking current `MemAvailable`/cgroup headroom or non-model requirements; `--ram` for the ForgeCore run path was advisory unless external supervisor; existing `plan`/preflight/`residency_plan` are planning/analysis, not service enforcement | Optimistic load/context attempts could proceed until native allocation failure/OOM; no typed capacity rejection at RAMforge boundary |
| Accounting mixed file-backed weights with anonymous requirements | `memory_intel::estimate_memory` includes full weights in `host_required_bytes`; legacy repack assumptions add ~half weights; `residency_plan` has a separate plan but not service admission | A large file-backed model appears as an impossible anonymous requirement, while actual compute/temp/headroom and cgroup headroom were not an enforced gate; weights vs reclaimable mapping was not explicit in admission |
| Unknown KV/non-KV state could not gate admission | N1 preserves `RequirementCertainty::Unknown` and non-KV SSM/indexer state; bounded runtime admission did not exist to reject on those unknowns | NemoChonk-shaped metadata could be treated as zero/anonymous or fail late inside native code instead of explicit typed RAMforge rejection |
| No post-load/post-context residency verification | `tensor_storage` facts existed and `memory_observation` exposed them, but bounded load/session did not verify host-only/file-backed tensor ownership or compare measured context/compute bytes to the admitted allowance | A plan could claim file-backed/no-repack but native placement/repack behavior was not checked; no fail-closed cleanup on mismatch |
| No service-level explicit token-ID input | Low-level `ForgeCoreSession::decode_tokens(&[u32])` accepted token IDs, but `InferenceService::generate`, probes and `service_server` `generate` all tokenized text through RAMforge's heuristic tokenizer; no vocabulary bound check before decode | A target whose text tokenizer pre-type is unvalidated could not be exercised with explicit tokens through the service/protocol without falsely claiming tokenizer parity |
| Lifecycle/cleanup not bounded-specific | Pre-load rejection paths did not exist; context creation re-admission did not exist; `unload` did not track/clear bounded admission/residency state; feature combinations (staging/callbacks/paged KV/draft/etc.) were not rejected as one bounded-CPU contract | Rejection/failure could leave model mapping or tokenizer allocated while host memory was tight; diagnostics did not distinguish admission vs residency vs context-measurement failures |

---

## 3. Implemented improvements and architectural scope

### 3.1 Bounded CPU policy and admission module

New module `crates/ramforge-runtime/src/bounded_cpu.rs` (re-exported from `ramforge_runtime`):

- **`BoundedCpuPolicy`** with explicit defaults:
  - `safety_headroom_bytes = 256 MiB` (`BOUNDED_CPU_DEFAULT_HEADROOM_BYTES`);
  - `max_host_utilization_bps = 8,000` (80%);
  - `max_context_tokens = 4,096`;
  - `max_sequences = 1`.
- **`BoundedCpuRequest`** for explicit context tokens, batch/micro-batch, threads, K/V cache types.
- **`evaluate_bounded_cpu_admission(machine, model, requirements, plan, policy)`** returns serializable `BoundedCpuAdmissionDecision` with:
  - outcome (`Admitted`/`Rejected`), typed `BoundedCpuRejection { code, detail }`;
  - per-component `BoundedCpuComponent` list with byte value (or `None` when unknown), certainty, and `BoundedCpuMemoryClass::{FileBackedModel, HostAnonymous, HostHeadroom, Unknown}`;
  - `model_file_bytes`, `model_payload_bytes`, `file_backed_model_bytes`;
  - known anonymous lower bound, anonymous required bytes (or `None` if unknown), headroom, combined requirement, effective host available, OS available, cgroup limit/current/available, swap diagnostics, remaining bytes;
  - assumptions and explicit unknowns; observation timestamp/sequence.
- **Plan/contract validation** rejects:
  - non-CPU placement, GPU layers, non-`cpu` device;
  - `load_mode != "mmap-no-prefetch"`;
  - `weight_repacking == true`;
  - sequence count above policy and context above policy;
  - invalid K/V cache types or KV recomputation failure.
- **Unknown-preserving admission**:
  - applies plan K/V cache types to a cloned `ModelRequirements` (dtype-aware KV accounting);
  - `compute-buffers` and `runtime-overhead` are explicit estimated anonymous components from `memory_intel::estimate_memory`;
  - `safety-headroom` is a separate policy component;
  - KV bytes unknown, model file/payload unknown, any recognized non-KV state (`ssm`, `indexer`, etc.) or other `unknown_requirements` produces a `Unknown` component and `RequiredResourcesUnknown` rejection; unknown KV/state is never replaced with zero;
  - file-backed model bytes are reported separately and **excluded** from the anonymous/non-reclaimable sum, with an explicit note that page cache reclaim is not a residency guarantee.
- **Host/cgroup capacity evaluation**:
  - effective host available uses OS `MemAvailable` and, when a cgroup limit is known, `min(os_available, cgroup_limit - cgroup_current)`;
  - a known cgroup limit with unknown current usage fails closed as `HostMemoryUnavailable`;
  - unknown OS available and cgroup headroom fails closed;
  - swap is reported but never counted as available host memory;
  - `InsufficientHostMemory` for required > available; `HostUtilizationExceeded` for required > available × utilization policy (default 80%).
- **Typed rejection codes**: `InvalidPolicy`, `InvalidPlan`, `NotCpuOnly`, `PrefetchNotDisabled`, `RepackEnabled`, `MultipleSequencesNotAllowed`, `ContextLimitExceeded`, `InvalidKvConfiguration`, `RequiredResourcesUnknown`, `HostMemoryUnavailable`, `InsufficientHostMemory`, `HostUtilizationExceeded`, `ResidencyNotFileBacked`, `ResidencyNotHostOnly`, `MeasuredContextExceedsAdmission`.
- **`verify_bounded_cpu_tensor_residency(&[TensorStorageInfo])`** returns a `BoundedCpuResidencyReport` proving (from native tensor storage facts) whether all tensors are host-resident and file-backed, with counts/bytes and failure details; empty/missing tensor storage is unverified/fail-closed.
- **Post-context fields** on the residency report track observed host context/compute bytes, whether they remained within admitted anonymous requirement (excluding headroom), and sample timestamp.

### 3.2 Plan and load-mode enforcement

- Added **`RuntimePlan::resolve_bounded_cpu(machine, requirements, model_path, request)`** in `runtime_plan.rs`:
  - builds a `RuntimeProfileKind::Custom` plan with CPU-only/0 GPU layers, `mmap-no-prefetch`, no repack, one sequence, no KQV/op offload, and requested K/V types/threads/batch/context;
  - warns that admission must still pass separately.
- **`RuntimePlan::validate`** now rejects unsupported `load_mode` strings; accepted adapter-forwarded values are `"mmap"` and `"mmap-no-prefetch"`. This closes the previous silent fallback to default mmap for unrecognized strings.
- **`InferenceService::load`** maps load mode explicitly:
  - `"mmap"` -> default mapped model;
  - `"mmap-no-prefetch"` -> `ForgeCoreModelOptions::with_no_prefetch()`;
  - anything else -> configuration error before native load.
  - Draft-model options use the same explicit mapping.

### 3.3 Service admission, residency and lifecycle

- New builder/getters on `InferenceService`:
  - `with_bounded_cpu(BoundedCpuPolicy) -> Result<Self, ServiceError>` (validates policy);
  - `bounded_cpu_policy()`, `bounded_cpu_admission()`, `bounded_cpu_residency()`.
- New typed service error: **`ServiceError::BoundedCpuAdmissionRejected(Box<BoundedCpuAdmissionDecision>)`**; `service_server::error_kind` returns `"bounded_cpu_admission_rejected"` and `Display` includes the typed rejection code/detail.
- **Pre-load contract checks (before `discover_model_set`/tokenizer/native load):**
  - bounded policy refuses speculative draft, CUDA paged KV, native KV snapshot cache, static/dynamic/CUDA expert boundaries, routing observation, staged layers, multi-device offload.
- **Pre-load admission (before tokenizer and native model load):**
  - parses model metadata only, builds `ModelProfile` and `ModelRequirements` for the plan context/batch, samples a fresh `MachineProfile`, evaluates admission;
  - on rejection stores the decision, returns `BoundedCpuAdmissionRejected`, and performs **no tokenizer or native model allocation**; service state does not advance to ModelLoaded.
  - on admission stores the decision and planning context (requirements/profile) for later boundaries.
- **Post-load residency verification:**
  - after native model load and CPU placement checks, queries `ForgeCoreModel::tensor_storage()` and builds `BoundedCpuResidencyReport`;
  - any non-host tensor -> `ResidencyNotHostOnly`; any non-file-backed tensor or missing tensor storage -> `ResidencyNotFileBacked`; returns typed rejection, keeps policy, clears planning context, and drops local model/tokenizer allocations before returning.
- **Context admission boundary:**
  - after dropping any previous context, re-evaluates admission against a **fresh** machine profile using stored requirements/profile before opening a context;
  - rejection calls `unload()` (drops model/tokenizer and marks Terminated), retains the rejected decision for diagnostics, and returns typed rejection; caller must reload after memory changes.
- **Post-context measured check:**
  - after context open (and no staging/draft in bounded mode), measures native host context/compute bytes from `Context::memory_breakdown()`, records them in the residency report, and compares their sum to the admitted anonymous requirement;
  - exceeding the admitted allowance records `MeasuredContextExceedsAdmission`, unloads the model/context, and returns typed rejection.
- **Cleanup/unload:**
  - `unload()` clears bounded admission/residency/planning context (retaining the attached policy) and sets `Terminated`; failure paths above release model/session/tokenizer rather than retaining them under memory pressure.
  - Existing cooperative cancellation in `generate` remains unchanged: cancellation between decodes returns `ServiceError::Cancelled` and restores `Ready`/retains context for reuse; no new bounded-specific cancellation claim is made here (real-model cancellation is not exercised by N2-R).

### 3.4 Explicit token-ID input path

- Added **`TokenGenerationOptions`** (`prompt_tokens: Vec<u32>`, `max_tokens`, `temperature`, `top_k`, `top_p`) and additive **`InferenceService::generate_from_tokens`**.
- Existing `generate` now delegates through a shared private `generate_with_prompt_tokens` using the same prefix-cache/KV/decode/sampling/stats/cleanup loop; no behavior change for text prompts.
- Explicit-token path:
  - rejects CUDA paged-KV configuration as unsupported for this input path;
  - requires `Ready`, non-empty token IDs, loaded tokenizer, and validates every token ID is `< vocabulary size` before decode (`validate_prompt_token_ids`);
  - does not call `Tokenizer::encode`; generated text decoding still uses `Tokenizer::decoder`, and no tokenizer-parity claim is made.
- JSON-lines `service_server`:
  - additive optional `prompt_tokens` field on `generate`;
  - `prompt_tokens` and non-empty `prompt` are mutually exclusive (explicit invalid-request error);
  - existing `prompt` path unchanged.
- CLI `serve --bounded-cpu`:
  - rejects non-CPU device, non-zero GPU layers, staged chunk flags, or sequence_max > 1 before planning;
  - builds `RuntimePlan::resolve_bounded_cpu`, attaches `BoundedCpuPolicy::default`, does not attach staging request; load/session enforcement then applies.
  - No CLI flag for explicit tokens was added; explicit tokens are available through the service API and `serve` JSON-lines protocol.

### 3.5 Public API / compatibility notes

- Existing public types, fields, enum variants and wire JSON fields are preserved. Additions are additive:
  - new module `bounded_cpu` and exported types/functions;
  - new `RuntimePlan::resolve_bounded_cpu`;
  - new `InferenceService` methods and `TokenGenerationOptions`;
  - new `ServiceError::BoundedCpuAdmissionRejected(Box<...>)` variant (callers with exhaustive `ServiceError` matches must add it; boxed to limit enum growth);
  - optional JSON-lines `prompt_tokens` request field; optional CLI `--bounded-cpu` flag.
- Deliberate hardening change: unsupported `load_mode` strings now fail in `RuntimePlan::validate`/`InferenceService::load` instead of silently using default mmap. Existing supported values `"mmap"`/`"mmap-no-prefetch"` behave as before (with `mmap-no-prefetch` explicitly forwarded). Workspace tests pass.
- `INFERENCE_SERVICE_API_VERSION` remains `8`; this is an additive extension, not a removed/renamed contract. No forgeCORE pin/native/API/ABI change.

---

## 4. Resource admission and failure semantics

### 4.1 Components and unknowns

For an admitted candidate the decision reports:

| Component | Class | Accounting |
|---|---|---|
| `model-file` | `FileBackedModel` | GGUF file mapping; excluded from anonymous requirement; reclaimable page cache, not a residency guarantee |
| `model-payload` | `FileBackedModel` | payload inside mapping; excluded from anonymous requirement |
| `kv-cache` | `HostAnonymous` or `Unknown` | dtype-aware KV estimate; unknown/refused KV -> `RequiredResourcesUnknown` |
| `non-kv-state:<kind>` | `Unknown` | each recognized SSM/indexer/non-KV state kind; unknown bytes -> `RequiredResourcesUnknown` |
| `compute-buffers` | `HostAnonymous` (Estimated) | `memory_intel::estimate_memory` compute allowance; not measured |
| `runtime-overhead` | `HostAnonymous` (Estimated) | 512 MiB conservative runtime/backend/context allowance; not measured |
| `safety-headroom` | `HostHeadroom` | policy headroom (default 256 MiB), kept free in host available memory |

- `host_anonymous_required_bytes` = known anonymous components (KV + compute + runtime), or `None` when required unknowns exist.
- `host_required_with_headroom_bytes` = anonymous requirement + policy headroom, or `None` when unknown.
- `host_available_bytes` = effective min(OS `MemAvailable`, cgroup limit − cgroup current) with fail-closed handling for unknown cgroup usage.
- Unknown requirements are surfaced in `unknowns` and `components` with `bytes=None`/`Unknown`; they never become zero.

### 4.2 Typed rejection examples

| Condition | Rejection code |
|---|---|
| Non-CPU plan / GPU layers / wrong device | `NotCpuOnly` |
| `load_mode` not `mmap-no-prefetch` | `PrefetchNotDisabled` |
| `weight_repacking=true` | `RepackEnabled` |
| sequence count > policy or context > policy | `MultipleSequencesNotAllowed` / `ContextLimitExceeded` |
| invalid K/V type or KV recomputation failure | `InvalidKvConfiguration` |
| KV/model bytes unknown, non-KV state present, other unknown requirements | `RequiredResourcesUnknown` |
| OS/cgroup capacity unavailable or cgroup usage unknown | `HostMemoryUnavailable` |
| requirement + headroom > effective available | `InsufficientHostMemory` |
| requirement + headroom > available × 80% policy | `HostUtilizationExceeded` |
| post-load non-host tensor | `ResidencyNotHostOnly` |
| post-load non-file-backed tensor or empty tensor storage | `ResidencyNotFileBacked` |
| observed context+compute > admitted anonymous requirement | `MeasuredContextExceedsAdmission` |

`BoundedCpuAdmissionDecision` retains all components/unknowns/observed capacity values with the rejection so callers can log or report precise reasons.

---

## 5. File-backed residency and lifecycle guarantees

| Boundary | Guarantee implemented | Failure/cleanup behavior | Tested in N2-R |
|---|---|---|---|
| Plan resolution | Bounded builder enforces CPU-only, 0 GPU layers, `mmap-no-prefetch`, no repack, 1 sequence, no KQV/op offload; validation rejects unsupported load modes | Configuration error before load | Unit/integration: plan fields + non-bounded plan typed rejection |
| Pre-load admission | Policy/feature conflicts and host/cgroup/unknown-resource checks run after metadata discovery and **before tokenizer/native model load** | Stores decision, returns typed rejection, no tokenizer/model allocation, state unchanged (Empty test) | Integration: synthetic fixture rejects `RequiredResourcesUnknown` before native load; non-bounded plan rejects `PrefetchNotDisabled`; state/model/context remain empty |
| Native model mount | `ForgeCoreModelOptions` maps only `mmap`/`mmap-no-prefetch`; bounded policy disallows repack and GPU | Unsupported mode/bounded conflict rejected before native call | Unit/check + existing workspace tests |
| Post-load residency | Native `tensor_storage()` must be non-empty and report every tensor `is_host && file_backed`; report counts/bytes stored | Typed rejection (`ResidencyNotHostOnly`/`ResidencyNotFileBacked`), local model/tokenizer dropped, planning context cleared, policy retained | Pure `verify_bounded_cpu_tensor_residency` tests cover verified/non-file-backed/non-host/empty; actual native load path not executed in N2-R |
| Pre-context re-admission | Fresh machine sample re-evaluates admission after dropping previous context and before `open_context` | Rejection calls `unload()` (drops model/tokenizer), state Terminated, rejected decision retained | Code path; not native-loaded in N2-R |
| Post-context measurement | Native host context+compute bytes compared with admitted anonymous requirement (excluding safety headroom); recorded in residency report | Exceedance unloads model/context and returns typed rejection | Code path; not native-loaded in N2-R |
| Explicit unload | `unload()` clears session/model/tokenizer/staging/planning context and bounded admission/residency while retaining attached policy | Cleanup test covers rejection followed by unload; cleanup on real loaded model covered by existing service tests | Integration: rejection + unload clears decision/residency, keeps policy, state Terminated |
| Cancellation | Existing `generate` cancellation path unchanged; returns `Cancelled`, resets `Ready`, context remains reusable | No new bounded-specific cancellation state added | Not newly tested/real-model tested in N2-R; existing ignored real tests remain ignored |

**Unverified native assumptions (must be checked after pin adoption/N3):** actual native `tensor_storage()` flags for the target/small model with `MmapNoPrefetch` + `use_extra_bufts=false`; actual native `Context::memory_breakdown()` host bytes at tiny context; whether a real model has any tensor reported non-file-backed even without repack. The new enforcement deliberately fails closed if those facts violate the contract rather than assuming.

---

## 6. Tests, commands and actual results

Environment: existing verified pinned native tree via `FORGE_LLAMA_DIR` + `LD_LIBRARY_PATH`; **no native rebuild, pin change, model artifact load or real inference**.

| Command / test | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | **exit 0** (pre-existing workspace warnings; no new errors; no native/source change outside RAMforge)
| `cargo clippy --workspace --all-targets --locked` | **exit 0** (pre-existing workspace warnings; new bounded-CPU types/implementation compile clean; no `-D warnings` claim)
| `cargo test --workspace --locked --lib --tests` | **1,303 passed / 0 failed / 138 ignored** across **44 targets** (N1 baseline 1,291 passed; +12 new tests) |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1,303 passed / 0 failed / 138 ignored** across **44 targets** |
| `cargo test -p ramforge-runtime --lib bounded_cpu --locked` | **6 passed / 0 failed** |
| `cargo test -p ramforge-runtime --test bounded_cpu_foundations --locked` | **4 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib prompt_token_id_validation --locked` | **1 passed / 0 failed** |
| `cargo test -p ramforge-runtime --lib request_accepts_explicit_prompt_tokens --locked` | **1 passed / 0 failed** |
| New unit tests (`bounded_cpu::tests`) | admitted file-backed accounting excludes weights; unknown KV/non-KV typed rejection; non-bounded plan rejected; insufficient memory/utilization typed rejections; cgroup headroom & unknown cgroup usage fail closed; tensor residency verified/non-file-backed/non-host/empty |
| New integration tests (`tests/bounded_cpu_foundations.rs`) | bounded plan contract fields; synthetic `nemochonk`-shaped metadata fixture rejected `RequiredResourcesUnknown` before tokenizer/native load with state/model/context empty; non-bounded plan rejected `PrefetchNotDisabled` before native work; explicit token generation rejects non-Ready without tokenizing |
| New service/protocol tests | prompt token IDs bounded by vocabulary (out-of-range/zero vocab rejected); JSON-lines request accepts `prompt_tokens` and defaults remain bounded |
| `rustfmt --check` on new/modified new files (`bounded_cpu.rs`, `bounded_cpu_foundations.rs`) | clean |
| `git diff --check` / added-line path hygiene | clean; no private absolute model paths in docs/Hub |

Notes:
- The 44th target is the new `bounded_cpu_foundations` integration target; ignored tests remain existing real-model/CUDA/benchmark/cgroup tests that require explicit fixtures/hardware and were not run.
- Synthetic fixture test confirms metadata-only admission/rejection semantics, **not** real execution or NemoChonk compatibility.
- No `cargo fmt --all` bulk formatting was performed; baseline is not rustfmt-clean, and unrelated files were not formatted.
- No model context was opened; no tokenizer text execution occurred; no inference was attempted. **Manual validation: NOT TESTED.**

---

## 7. Remaining dependencies and what remains untested

### 7.1 Provider/native/tokenizer dependencies (external to N2-R)

N2-I brief / forgeCORE N2 response established:
- Upstream llama.cpp `master` already implements `nemochonk` (PR #35028, commit `80ca635e...`; MTP `3ea58b12...`; later refactor `b8cf501a...`) and `tekken-num3` (added `78feec06...`, present in v0.9.0–v1.2.0; absent at pinned `v0.5.0`).
- Smallest justified native increment is **pin advancement + rebase/adoption of the forgeCORE 14-patch series** (v0.5.0 is ~2,300 commits behind), with exact manifest, checksums, `forge-sys`/ABI update, native builds/tests and separate authorization. Staying at the pin would require provider-owned architecture implementation.
- Canonical native N3 execution does **not** require forgeCORE `DType`/`QuantFormat` MXFP4 changes; those affect `gguf::inspect` and external MXFP4 expert streaming.
- Actual per-layer KV/SSM/indexer state byte facts are available in upstream source after pin advancement and must be measured through the adopted provider/native context; RAMforge keeps NemoChonk KV/non-KV state unknown and bounded admission correctly rejects it today.
- Native tokenizer `tekken-num3` load/encode/decode and parity remain unvalidated; RAMforge's heuristic tokenizer is not claimed equivalent.
- Dynamic GPU expert streaming/async overlap remains N4/separate authorization.

### 7.2 Capabilities that progressed independently vs depend on provider

| Capability | RAMforge-independent now? | Remaining dependency |
|---|---|---|
| Bounded CPU policy/plan/admission/accounting with file-backed vs anonymous split | **Yes — implemented/tested** | N2-I not required for policy |
| Service pre-load admission, post-load residency verification, context re-admission, cleanup/diagnostics | **Yes — implemented; native success path not executed on real model** | Actual adoption of richer native facts/pin is needed to run N3; native `tensor_storage`/`memory_breakdown` behavior for target must be measured after pin adoption |
| Explicit token-ID service/protocol input with vocabulary validation | **Yes — implemented/tested pure/protocol** | Model load/execution still needs native `nemochonk`; text prompt execution still needs native `tekken-num3`/RAMforge tokenizer parity; no tokenizer-parity claim |
| NemoChonk bounded inference | **No** | Provider/native pin advancement + rebase/manifest/adoption (`N2-I`/future), measured native KV/SSM/indexer state/memory breakdown, tokenizer validation, separate N3 authorization |
| Dynamic GPU expert streaming/async overlap | **No / out of scope** | Provider MXFP4 safe dtype/callback admission and Stage 0/async gates; N4 |

### 7.3 Newly discovered/cross-repository questions for N2-I

1. After an adopted post-NemoChonk pin, does native model load with `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH` + `use_extra_bufts=false` cause forgeCORE `Model::tensor_storage()` to report **all** tensors `is_host=true` and `file_backed=true`? If any tensor is anonymous/repacked, RAMforge's bounded residency contract must know the exception rather than fail unexpectedly.
2. At the proposed tiny context/ubatch, do actual host `Context::memory_breakdown()` context/compute bytes stay within RAMforge's conservative admitted anonymous allowance (compute estimate ~256 MiB + 512 MiB runtime + KV/state + 256 MiB headroom)? Any systematic overshoot should be reported so RAMforge policy/estimates can be corrected before N3.
3. What authoritative per-layer KV, SSM and indexer state bytes and reload/cleanup facts can be measured/exposed after pin adoption to replace NemoChonk's explicit `RequiredResourcesUnknown` rejection? N2 said a minimal new provider API is not justified now; measurement can start with existing `Context::memory_breakdown`/`state_size` and provider docs.
4. Confirm native `tekken-num3` load/encode/decode behavior and how RAMforge should treat its consumer tokenizer vs native tokenizer for text prompts after adoption; explicit token IDs avoid text tokenization but model load still requires native pre-type support.
5. Confirm no provider changes are required by N2-R itself; N2-R requests only adoption/validation facts under the separate N2-I/pin-adoption workstream.

---

## 8. Coordination, Git and Hub state

- **RAMforge starting HEAD:** `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` (clean).
- **N2-R implementation:** committed on `main` in this campaign; final commit hash and public push state recorded in RAMforge issue #22 and Project #6 README at closeout. No forgeCORE/pin/native changes.
- **Provider pin:** `55166f98327187c45be245c7b734e90555ab2192` unchanged; native 13 patches/29 files at `v0.5.0` `7fe450e1...`; public forgeCORE `2670523...` (14/29) not adopted.
- **Tracking/coordination:** RAMforge tracking issue #22 (`https://github.com/NeonMC23/RAMforge/issues/22`, Project item `PVTI_lAHOBCifs84BwXpczhT3EOs`); N2-R shared campaign item `PVTI_lAHOBCifs84BwXpczhT3ERg`; N2-I provider brief forgeCORE issue #10 / Project item `PVTI_lAHOBCifs84BwXpczhT3NdQ` (open; linked through Project #6).
- **Hub README:** updated with N2-R implementation summary, repository/roadmap/open-handoff/journal entries and read back; manual validation NOT TESTED.
- **No NemoChonk execution support, no pin adoption, no async/pipeline authorization, no hardware validation claim.**

---

## 9. N2-I convergence addendum (2026-12-22)

N2-I provider-readiness convergence reconciled forgeCORE's published N2-I evidence (`forgeCORE` public `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce`, evidence `3c9ce1b15d8a58318378d931ef436950f3ca3c60`, code baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`) with this N2-R implementation and N1/N2 requirements. Full reconciliation and decision: [`../N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`](../N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md) (RAMforge tracking issue #23).

- **Provider readiness:** **no forgeCORE provider change is required** for the N2-R bounded CPU path; existing stable contracts at pin `55166f9` supply all consumed facts/APIs. The provider brief Q1–Q5 are answered and Q1 (no change / keep pin `55166f9`) is confirmed. Pin remains `55166f9` (13 patches/29 files at `v0.5.0` `7fe450e...`); public `635cc40`/14-patch series is not adopted.
- **Fixture evidence (not NemoChonk):** provider tiny-fixture probe observed all tensors host+file-backed (12/12 `tiny-llama`, 37/37 `tiny-qwen2moe`), requested context 64 → effective `n_ctx=256`, host context+compute 8,192 + 53,056 B / 32,768 + 58,304 B, and `state_size` 17/20 B serialization-only. `Context::memory_breakdown` also contains a `CPU_Mapped` entry with `device_name=""` and model bytes only; summing `context_bytes+compute_bytes` excludes it as intended.
- **Confirmed N2-R consumer gaps (mandatory pre-N3, not fixed in N2-R/N2-I convergence docs):**
  1. **Effective padded context/sequence policy (X1):** N2-R checks requested context/sequence against policy (`bounded_cpu.rs:338-357`), but `create_session` only rejects zero effective context (`inference_service.rs:4785-4790`) and does not enforce effective padded `n_ctx`/`n_ctx_seq`/`n_seq_max` against `BoundedCpuPolicy` or re-admit with effective context tokens. Fix required before N3.
  2. **Finite-logit guard (X2):** forgeCORE returns exact native logits without sanitization and leaves finiteness to the consumer; `sampling.rs`/continuous generation in `inference_service.rs` do not reject NaN/Inf logits. Add a finite-logit guard and N3 determinism checks before any execution-readiness claim.
- **N3 decision:** **NO-GO for starting NemoChonk bounded CPU N3 at this baseline.** Pinned native has no `nemochonk`/`tekken-num3` source support; NemoChonk KV/SSM/indexer state remains unknown (N2-R correctly rejects `RequiredResourcesUnknown`); pin advancement + 14-patch rebase/adoption, target residency/memory/state/tokenizer validation, the two RAMforge fixes above, and explicit N3 authorization are mandatory prerequisites (M1–M6 in the convergence report). Provider-contract readiness alone is necessary but not sufficient.
- **Validation:** N2-R targeted bounded-CPU regression tests were re-run in N2-I convergence: 12 passed / 0 failed (6 `bounded_cpu` unit, 4 `bounded_cpu_foundations` integration, 2 service/protocol); no real-model load/context/tokenizer/inference, no hardware validation, no provider/native/pin change; manual validation **NOT TESTED**.

---

## 10. M5 runtime safety closure addendum (2026-12-22)

M5 (`M5-BOUNDED-CPU-RUNTIME-SAFETY-CLOSURE`) resolved both N2-R gaps recorded in §9 at RAMforge commit `56af2c6d3fa6b5de06a4a407d327802f030afc59` (report: [`../M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/README.md`](../M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/README.md); RAMforge issue #24 / item `PVTI_lAHOBCifs84BwXpczhT4fdY`; shared item `PVTI_lAHOBCifs84BwXpczhT4fgo`).

- **X1 effective padded context/sequence policy:** `BoundedCpuEffectiveConfiguration` / `validate_bounded_cpu_effective_configuration` / `effective_bounded_cpu_requirements` enforce native effective `n_ctx`/`n_ctx_seq`/`n_seq_max`/`n_batch`/`n_ubatch` against the policy; `InferenceService::create_session` re-admits with effective requirements and fresh machine observations or rejects with typed `BoundedCpuAdmissionRejected` and unload cleanup; effective values are recorded and update stored requirements/admission on success.
- **X2 finite-logit safety:** `sampling::validate_finite_logits` rejects NaN/+Inf/-Inf before sampling; checked sampling across direct token/text generation, batched, CUDA paged-KV, continuous and legacy paths plus speculative argmax/verification reject non-finite logits instead of silently sampling or substituting tokens.
- **Validation:** 11 new tests; workspace **1,314 passed / 0 failed / 138 ignored** across 44 targets parallel and serial; check/clippy exit 0; `git diff --check` clean; no real model context/inference, no NemoChonk access/load, no hardware validation; **manual validation NOT TESTED**. Provider pin/native series/external repositories unchanged; no forgeCORE task created. N3 remains NO-GO (M1–M4/M6 open/unauthorized).

---

## 11. M1–M4 NemoChonk native readiness baseline addendum (2026-12-22)

The next Hub phase `M1-M4-NEMOCHONK-NATIVE-READINESS` opened with RAMforge readiness assessment [`../M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`](../M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md) (RAMforge issue #25 / shared phase `PVTI_lAHOBCifs84BwXpczhT5-Ps`). N2-R/M5 remain the implemented/tested RAMforge bounded CPU foundation; target NemoChonk evidence is still absent: M1 native compatibility is design-only (forgeCORE public `1e6b48c`, N2.1 proposed target `517de4be6`/`b13531`, all 14 patches need semantic re-authoring, target unbuilt; N2.2 #12 open with no evidence), M2 target load/residency/effective-config/memory/cleanup guarantees unverified, M3 authoritative state bytes absent (`RequiredResourcesUnknown` fail-closed correct), M4 `tekken-num3` source-only/unvalidated. **N3 remains NO-GO**; no pin/native/model/hardware change; manual validation NOT TESTED.
