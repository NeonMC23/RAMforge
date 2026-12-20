# N1 — Generalized metadata & admission hardening (2026-12-20)

**Campaign:** `N1-GENERALIZED-METADATA-ADMISSION-HARDENING` (RAMforge repository only)
**Status:** **implementation and tests complete for RAMforge scope**; N2 provider/native work and N3 first real inference remain **NOT STARTED / NOT AUTHORIZED**
**Baseline:** `main` `0b9f38fcc17650a8a9b9d44a089d71708917f921` (N0 docs)
**N1 code commits:** `5d93e4bda5582ab68890d67f1d513a52b75db517` — `feat(metadata): harden generic geometry, KV and capability admission (N1)`; `50fb8b0b6f515f39f8895f0936e815a138caccd2` — `fix(metadata): align expert layout validation with native ne[2] convention`
**Dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; verified pinned native tree 13 patches / 29 files at upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; no native rebuild or patch change
**Counterpart audit:** forgeCORE read-only audit `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (public `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`; issue #8 closed/Done; response comment on RAMforge #19 `#issuecomment-7891313878`) confirmed the format/expert/KV/capability facts and reported no provider change required; no RAMforge files were modified by forgeCORE.
**Scope non-claims:** no NemoChonk-specific execution support, no full-model load, no inference/decode, no model file changes, no forgeCORE/Studio/root/llama.cpp edits, no performance or manual hardware validation claim.
**Manual validation:** **NOT TESTED**

## 1. Outcome

Generic metadata, tensor-geometry, MoE layout, KV/non-KV metadata, memory-estimate consistency and capability assessment foundations are now implemented and covered by unit and synthetic-fixture tests. The N0 NemoChonk findings are corrected as consequences of reusable RAMforge foundations, not architecture-specific paths:

- MXFP4 uses the pinned native 17-byte/32-element block geometry; physical tensor storage is corrected and checked for consistency.
- Routed expert layouts with trailing singleton dimensions are accepted after validation; non-contiguous or ambiguous expert axes are rejected with precise errors instead of being sliced incorrectly.
- Per-layer KV metadata, explicit K/V lengths and non-KV state (SSM/indexer) are represented explicitly; zero-entry/ambiguous per-layer KV metadata is refused rather than replaced with a scalar fallback.
- Inspection, planning, KV intelligence, memory estimation and the analytical forecast predictor share the KV accounting model and native 256-token padding semantics; unknown KV accounting degrades to explicit unknown/limitations and predictor abstention.
- Capability assessment reports metadata recognition, architecture registration, generic planning, per-backend implemented/validated claims and model preflight separately; unknown architectures are not upgraded to execution or validation.
- NemoChonk metadata remains **non-executable** on the current pin; N2 provider/native work and N3 inference remain blocked/not started.

## 2. Root causes confirmed by code inspection

1. **Format geometry duplication and incorrect MXFP4 size.**
   - `crates/ramforge-core/src/types.rs` hardcoded `GgmlType::MXFP4 => Some((32, 18)) // approx`.
   - `crates/ramforge-core/src/resource.rs` maintained a separate hardcoded "estimated type" list and byte formula.
   - `crates/ramforge-core/src/gguf.rs` used ceiling division for quantized tensor byte lengths while logical resource accounting rejected incomplete blocks, so descriptor sizing and logical accounting could disagree.
   - Product effect: 56 MXFP4 routed tensors in the N0 artifact were overcounted by 2,818,572,288 bytes, reported payload exceeded file size and tensor ranges overlapped.

2. **MoE expert-axis assumption.**
   - `crates/ramforge-runtime/src/weight_streaming.rs` compared `descriptor.dimensions.last()` to `expert_count`; 4D expert tensors with a trailing singleton (`[4096, 768, 512, 1]`) failed even though native routed layout uses `ne[2] == n_expert` with trailing `ne[3] == 1`.
   - `crates/ramforge-runtime/src/moe_routing.rs` computed per-expert byte ranges by dividing byte length by expert count without validating the axis, and documented the expert dimension as always outermost.
   - `crates/ramforge-runtime/src/cuda_dynamic_expert.rs` had a separate ad-hoc dimension check. Unsupported/non-contiguous layouts were not uniformly rejected.
   - forgeCORE's N1 counterpart audit independently confirmed the native pinned convention (`ne[2] == n_expert`, trailing `ne[3] == 1`, contiguous, `ne[0]`/`ne[1]` non-expert dimensions); follow-up code commit `50fb8b0` aligns RAMforge's shared resolver exactly to `ne[2]` rather than accepting arbitrary 2D/outermost layouts.

3. **Scalar-only KV metadata and duplicated KV formulas.**
   - `crates/ramforge-core/src/model.rs` read `attention.head_count_kv` as `Option<u64>`, silently returning `None` for per-layer arrays.
   - `crates/ramforge-runtime/src/model_architecture.rs` and `profiling.rs` had no per-layer KV fields, explicit K/V lengths or non-KV state representation.
   - `crates/ramforge-runtime/src/kv_intel/architecture.rs` (`KvArchitecture::from_model`) used explicit K/V lengths only when the CLI supplied them separately and otherwise fell back to scalar query-head MHA; it ignored SSM/indexer state.
   - `crates/ramforge-runtime/src/model_requirements.rs` had two divergent KV paths: the base path required a scalar `head_count_kv`, while `apply_kv_cache_types` fell back to query heads and derived `head_dim` from `embedding_length / head_count`, ignoring explicit `key_length`/`value_length` and native 256-token padding.
   - `crates/ramforge-runtime/src/intelligence/predict.rs` contained another scalar-derived KV formula and assumed a fixed 128 head dimension when metadata was incomplete.
   - Product effect: `kv inspect` used head_dim 256 while `plan`/`memory estimate` used 192; both ignored the per-layer array on the N0 artifact; non-256-multiple contexts disagreed with native padding.

4. **Capability concepts conflated in output.**
   - `crates/ramforge-runtime/src/support.rs` tracked inspect/plan/tokenizer/validated backend support, but inspect/plan JSON and human output did not expose separate metadata-recognition, architecture-registration, generic-planning, implementation, validation and model-preflight stages. An unregistered architecture could appear generically inspectable/plannable without a clear statement that execution implementation/validation were unclaimed.

5. **Incomplete metadata could become zero or an invented guess.**
   - `expert_accounting` summed `byte_length.unwrap_or(0)` and could compute active estimates despite unknown tensor lengths.
   - `ModelProfile`/inspect had no tensor-storage consistency summary; malformed/invalid metadata arrays and unsupported layouts were not uniformly surfaced as limitations.

## 3. Shared abstractions and mechanisms improved

### 3.1 Tensor format geometry and physical storage accounting

- Added `TensorGeometryCertainty` (`Exact` / `Approximate`) and `TensorFormatGeometry` with `byte_length_for_elements` in `ramforge-core::types`.
- Added `GgmlType::storage_geometry()` as the single source of truth used by `GgmlType::type_info()`, GGUF descriptor sizing (`gguf.rs`) and logical resource accounting (`resource.rs`). MXFP4 is exact `(block_size=32, block_bytes=17)` per the pinned native `block_mxfp4` layout; other previously approximate formats remain marked `Approximate`.
- GGUF descriptor sizing now uses the same complete-block/overflow rules as logical accounting; incomplete blocks remain unknown (`None`) rather than being rounded up differently.
- Added `TensorStorageSummary` + `GgufModel::tensor_storage_summary()` reporting known/unknown tensor lengths, total known bytes, max tensor end, file-size overrun, overlapping range pairs, consistency and human-readable limitations.
- `inspect` JSON now includes `tensor_storage`; profile notes surface storage/metadata limitations; `inspect` human output prints storage validation.
- `ExpertAccounting` now tracks `unknown_tensor_byte_lengths` and withholds active-expert/active-weight estimates when unknown lengths could change them.

### 3.2 Generic MoE expert-axis/layout handling

- Added `ExpertTensorGeometry` and `expert_tensor_geometry(tensor, expert_count)` in `moe_routing.rs`, aligned by follow-up commit `50fb8b0` with provider-confirmed native `ne[2]` convention:
  - requires at least 3 dimensions and `dimensions[2] == expert_count`;
  - requires all trailing dimensions (`ne[3]` and beyond) to equal 1 (3D or 4D trailing-singleton layouts);
  - rejects missing/wrong `ne[2]`, non-singleton trailing dimensions, unknown byte lengths, zero byte lengths and non-divisible byte lengths with precise errors;
  - records `expert_axis=2`, trailing-singleton count, `ne[0..2]` non-expert dimensions and validated per-expert bytes.
  - Existing synthetic tests with 2D expert fixtures were updated to native 3D `ne[2]` shapes; no real supported architecture regression was found.
- `weight_streaming::resolve_weight_unit` (and therefore `ExpertCatalog`/expert cache) uses the shared resolver instead of checking `dimensions.last()`.
- `moe_routing::expert_layout` validates routed tensors, accumulates validated per-expert bytes, leaves `per_expert_bytes=None` when layout/length validation fails, and exposes `limitations` per layer and overall.
- `moe_routing::expert_byte_ranges` uses the resolver and rejects non-contiguous/unsupported layouts.
- `cuda_dynamic_expert::build_tensor_metadata` uses the shared resolver and requires at least two non-expert dimensions for its callback slice logic.

### 3.3 Structured per-layer KV and non-KV state metadata

- `ModelArchitecture` now carries (all additive, serde-default for persisted compatibility):
  - `head_count_kv_per_layer` and `head_count_per_layer` arrays;
  - `key_length`, `value_length`, `sliding_window`;
  - `non_kv_state: Vec<NonKvStateMetadata>` for recognized SSM and indexer parameter metadata (`kind` + numeric `parameters` map);
  - `limitations` for missing/invalid/ambiguous metadata.
- `inspect_architecture` parses scalar vs array metadata explicitly, validates per-layer array lengths against `block_count`, records zero entries, and detects non-KV SSM/indexer metadata. Invalid scalar/array/typed values become limitations rather than guesses.
- `ModelProfile` gains additive serde-default copies of the same KV/non-KV fields and `kv_architecture()` to reconstruct the shared KV model.

### 3.4 Consistent KV accounting and explicit unknowns

- `KvArchitecture` now exposes `kv_heads_per_layer` and `non_kv_state`, adds `AttentionKind::Heterogeneous`, and adds `from_architecture`/`from_gguf` as the shared derivation path.
- Supported accounting:
  - scalar homogeneous `head_count_kv`;
  - uniform or heterogeneous all-positive per-layer `head_count_kv` arrays (summed by layer);
  - explicit K/V lengths where present, derived head dimension only when explicit metadata is absent;
  - native 256-token padding via the existing `allocated_context_tokens_checked`;
  - missing `head_count_kv` retains the documented MHA fallback but marks it as an assumption/unknown.
- Refused/unknown accounting:
  - per-layer arrays with zero entries (semantics of zero and non-KV state are not established) are rejected with positive/zero layer positions;
  - array-length mismatch and non-positive head counts are rejected;
  - SSM/indexer presence is explicit and excluded from KV bytes in assumptions/unknowns.
- `ModelRequirements` base estimation and `apply_kv_cache_types` now use `KvArchitecture::from_architecture`; metadata-unsupported KV becomes `RequirementBytes::unknown` with exact detail instead of a false scalar number, while `plan` still succeeds and reports `kv_capacity.estimated_bytes=null` / `certainty=unknown`; overflow remains explicit.
- `memory_intel::estimate_memory` propagates requirement unknowns (KV unavailable, non-KV state not modelled) into `MemoryEstimate.unknowns` and lowers confidence.
- `intelligence/predict.rs` now uses `ModelProfile::kv_architecture()` and abstains (returns no analytical resource accounting) when KV metadata is unsupported instead of inventing a scalar estimate.
- CLI `kv inspect`, `inspect`, `plan` and `support` expose structured metadata/unknowns/limitations; `kv inspect` failure JSON includes `architecture_metadata` with per-layer and non-KV state details.

### 3.5 Explicit capability stages

- Added `ModelCapabilityAssessment` and `BackendCapabilityAssessment` in `support.rs` with:
  - `metadata_recognized`;
  - `architecture_registered`;
  - `generic_planning_supported` + `planning_scope`;
  - per-backend `implemented`, `validated`, `model_preflight_available`, `model_preflight_reasons`;
  - `limitations`.
- `capability_assessment(model)` is metadata-only and never upgrades an unregistered architecture or a model with unsupported formats into execution.
- Surfaced in `inspect` and `plan` JSON (`capability_assessment`), human inspect/plan output, and a capability-stage legend in `support`.
- **Compatibility note:** current capability registry entries carry validated execution claims, so `implemented` and `validated` fields are equal for existing entries; unregistered/inspect-only architectures report both false and explicit reasons. The fields are separate to preserve the distinction for future evidence states without inventing an implemented-but-unvalidated claim now.

### 3.6 forgeCORE counterpart audit alignment

forgeCORE's independent read-only audit (issue #8, public docs commit `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`, response on RAMforge #19 `#issuecomment-7891313878`) confirmed:

- **Q1/MXFP4:** pinned native `GGML_TYPE_MXFP4=39`, `QK_MXFP4=32`, `block_mxfp4` is 17 bytes (1 E8M0 scale + 16 packed bytes); no alternate/versioned MXFP4 block layout was found; NVFP4 is a separate type (`id 40`, 64 values / 36 bytes) and must not be conflated with MXFP4. RAMforge's 17-byte exact table matches; no provider change requested.
- **Q2/expert axis:** native routed-tensor convention is `ne[2] == n_expert`, `ne[3] == 1`, contiguous, `slice_bytes = tensor_bytes / n_expert`; `ne[2]` is the expert axis, not `ne[3]`/last dimension. `Model::expert_tensors()` requires a loaded native model and there is no metadata-only provider helper; pinned native has no `nemochonk` architecture support and CUDA validated dtypes exclude MXFP4. RAMforge follow-up `50fb8b0` aligns generic layout validation to this convention.
- **Q3/per-layer KV & non-KV state:** forgeCORE public model getters expose layer-0 scalar values only and no per-layer KV/head-dim/SSM/indexer/hybrid state geometry; its GGUF inspector does not represent MXFP4/Q5_0. Provider confirms there are no authoritative provider/native semantics for NemoChonk hybrid KV/SSM/indexer state at this pin, so RAMforge must parse arrays/explicit dimensions/non-KV metadata itself and surface unknowns/unsupported (as N1 does).
- **Q4/capability taxonomy:** forgeCORE has evidence classes/capability bits/typed `Unsupported` errors/non-claims, not a public five-level consumer taxonomy; it suggested RAMforge keep its consumer taxonomy/preflight while provider records implemented/tested/hardware-validated facts separately. N1's staged assessment follows that boundary.
- **Additional provider facts (not N1 blockers):** `QuantFormat::from_dtype` omits `DType::Q5_0` even though geometry exists, so forgeCORE `gguf::inspect` rejects Q5_0; `reference::quant` is a separate frozen oracle; provider memory facts (`size_bytes`, `tensor_storage`, `memory_breakdown`, `state_size`, device memory, runtime stats) are not admission/policy/residency proof; no provider admission/budget/planning API exists and RAMforge owns policy. Optional provider P1–P4 follow-ups are future/unauthorized, not N1 requirements.

## 4. Implementation and test coverage

| Area | Primary files | Added/updated coverage |
|---|---|---|
| Format geometry | `crates/ramforge-core/src/types.rs`, `gguf.rs`, `resource.rs` | MXFP4 exact `(32,17)` geometry; parser 4D MXFP4 byte length 68 vs old 72; incomplete-block unknown; resource exactness; no overcount. |
| Physical storage summary | `crates/ramforge-core/src/model.rs`, CLI/profile | Consistent, overlapping, file-size-exceeded and unknown-length summaries; inspect JSON/human projection. |
| Expert layout/catalog | `moe_routing.rs`, `weight_streaming.rs`, `cuda_dynamic_expert.rs`, via `expert_cache.rs` | Native `ne[2]` + trailing-singleton layouts accepted (3D and 4D); non-singleton trailing dims, wrong/missing `ne[2]`, 2D, non-contiguous and missing axes rejected; byte ranges and layout limitations; 4D MXFP4 catalog per-expert bytes; existing 3D DeepSeek-style fixtures still pass. |
| Structured KV/non-KV metadata | `model_architecture.rs`, `profiling.rs` | Per-layer arrays, explicit K/V lengths, SSM/indexer state, zero-entry/invalid-type/length-mismatch limitations; inspect/profile metadata exposure. |
| KV consistency/estimates | `kv_intel/architecture.rs`, `model_requirements.rs`, `memory_intel/estimate.rs`, `intelligence/predict.rs` | Positive per-layer arrays summed; zero arrays refused; explicit K/V lengths honored; 256-token padding parity; plan/memory unknown propagation; predictor abstention path; existing scalar/Q8/Q4 accounting preserved. |
| Capability assessment | `support.rs`, CLI | Separate recognition/registration/planning/implemented/validated/preflight stages for legacy, forgeCORE-validated, format-blocked and unknown architectures; no false positive execution. |
| End-to-end synthetic fixture | `crates/ramforge-runtime/tests/metadata_foundations.rs` | Synthetic hybrid-MoE fixture (4D MXFP4 trailing-singleton expert tensors, per-layer KV array with zero entries, explicit K/V lengths, SSM/indexer metadata) exercises parser, storage summary, architecture metadata, profile, capability, KV refusal, requirements/apply, memory estimate, expert layout/catalog/slicing, accounting and planning; NemoChonk-shaped metadata remains non-executable. |

### 4.1 NemoChonk metadata-only smoke (rebuilt CLI, no payload load/inference)

Using the rebuilt `target/debug/ramforge` with the pre-existing verified pinned native loader path:

- `inspect --json --max-tensors 2000`: total tensor bytes **53,363,567,164** (was 56,182,139,452), tensor storage consistent=true, overlapping pairs=0, exceeds_file_size=false, unknown lengths=0; MXFP4 bucket **47,915,728,896**; routed bytes **47,915,728,896**; active-weight arithmetic **6,383,692,348**; capability assessment metadata_recognized=true, architecture_registered=false, generic_planning=true, both legacy/forgeCORE implemented/validated/preflight=false.
- `moe catalog --json`: **rc 0**; 28 MoE layers, 14,336 total experts, total routed bytes **47,915,728,896**, layer 3 expert bytes **3,342,336** (previously failed with outermost dimension 1 vs expert_count 512).
- `moe inspect --json`: routed bytes **47,915,728,896**, shared bytes **748,683,264**, per-expert min/max **3,342,336**, `executable=false`, no layout limitations.
- `kv inspect --json`: `supported=false`; precise reason reports 32 zero entries at positive layers `[3, 7, 12, 17, 22, 27, 32, 36]`; `architecture_metadata` includes the 40-element per-layer array and SSM/indexer metadata; no scalar 16-head fallback.
- `plan --ram 8G --context 256 --json`: execution preflight unavailable; `kv_capacity.estimated_bytes=null`, `certainty=unknown`, unknown requirements include KV accounting refusal and non-KV state; expert routed bytes corrected to 47,915,728,896.
- `memory estimate --context 256 --gpu-layers 0 --json`: weights **53,363,567,164**, KV bytes 0 with explicit unknowns (KV unavailable + SSM/indexer not included), confidence 3000 bps; no false KV allocation number presented as known.
- `support`: capability-stage legend present; MXFP4 still unsupported for legacy execution.

These commands read headers/descriptors/metadata only; no model context was created and no tensor payload was consumed for inference.

## 5. Validation commands and actual results

Environment: `FORGE_LLAMA_DIR=<existing verified pinned native tree>` and `LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin"` for build/test linking; no native build, patch, or pin change.

| Command | Result |
|---|---|
| `cargo check --workspace --all-targets --locked` | exit 0; pre-existing workspace warnings remain |
| `cargo clippy --workspace --all-targets --locked` | exit 0; existing workspace Clippy warnings remain (baseline is not `-D warnings` clean); no new Clippy warning in the N1 additions |
| `cargo test --workspace --locked --lib --tests` | **1,291 passed; 0 failed; 138 ignored** across 43 test targets |
| `cargo test --workspace --locked --lib --tests -- --test-threads=1` | **1,291 passed; 0 failed; 138 ignored** across 43 test targets |
| `cargo test -p ramforge-core --locked --lib --tests` | **159 lib tests + 1 fixture test passed; 0 failed** |
| `cargo test -p ramforge-runtime --test metadata_foundations --locked` | **1 passed; 0 failed** |
| `git diff --check` | clean |
| New integration test formatting check (`rustfmt --check crates/ramforge-runtime/tests/metadata_foundations.rs`) | clean |
| CLI metadata-only smoke commands above | all successful with expected corrected/unknown/fail-closed outputs |

Notes on test scope:

- Non-ignored tests in the workspace passed; ignored tests are existing model/hardware/benchmark tests requiring local fixture/model environment or CUDA hardware and were not executed for N1.
- Full-repo `cargo fmt --all` is not enforced at this baseline because the existing tree is not rustfmt-clean; an attempted bulk format was reverted so the commit contains only scoped implementation/test changes (new integration test is rustfmt-clean).
- No real-model load/hardware test or manual validation was performed; **manual validation: NOT TESTED**.

## 6. Existing architecture compatibility findings

- Existing `llama`/`qwen2` dense legacy behavior is preserved; all prior CPU workspace tests pass.
- Scalar KV metadata and homogeneous MHA/GQA/MQA classification retain previous results; existing Q8_0/Q4_0 block accounting tests at 256/512-token multiples remain exact.
- Contexts not divisible by 256 now use the same native-padded KV accounting across `kv inspect`, `plan`, `memory estimate` and forecast resources; this is a deliberate consistency correction matching existing `KvArchitecture` native padding semantics.
- Explicit K/V lengths are now honored in `plan`/`memory estimate`/forecast, fixing underestimates for models whose explicit lengths differ from `embedding_length / head_count` (for example DeepSeek-style metadata) without changing supported architecture registry claims.
- All-positive per-layer KV arrays now compute summed layer KV; zero-containing arrays are intentionally unsupported/unknown until provider/native semantics are established.
- MXFP4 remains absent from legacy inference format support and dynamic CUDA expert validated dtypes; N1 corrects accounting only and does not add execution support.
- Public API compatibility: additions are additive structs/fields/variants (`TensorFormatGeometry`, `TensorStorageSummary`, `ExpertTensorGeometry`, `NonKvStateMetadata`, `ModelCapabilityAssessment`, `BackendCapabilityAssessment`, `KvArchitecture` fields, `ModelProfile` serde-default fields, `ExpertLayout`/`ExpertLayerLayout` limitations, `ExpertAccounting.unknown_tensor_byte_lengths`, `AttentionKind::Heterogeneous`, CLI JSON fields). Existing fields/messages used by supported paths remain; persisted `ModelProfile`/`ModelArchitecture` old records deserialize with serde defaults.
- No forgeCORE pin/code/native/API changes; no async pipeline or NemoChonk execution support added.

## 7. Remaining unknowns and unsupported cases

1. **Per-layer KV zero semantics and hybrid state bytes:** NemoChonk-like per-layer `head_count_kv` arrays with zeros, SSM/indexer state layout and their interaction with native cache allocation remain unvalidated; N1 deliberately reports KV bytes unknown rather than guessing. Native/provider facts are needed (handoff #19).
2. **Non-KV state accounting:** SSM/indexer metadata is represented and surfaced in limitations/unknowns, but no byte formula or residency model exists; memory estimates exclude those bytes explicitly.
3. **NemoChonk execution:** architecture remains unregistered/unimplemented/unvalidated in RAMforge and absent from the pinned native substrate; MXFP4 routed execution remains unsupported. N2 provider/native work and N3 first bounded inference remain proposed/not started.
4. **Capability evidence states:** the registry currently only records validated claims, so implemented and validated fields coincide for existing entries; no implemented-but-unvalidated architecture entry exists. Native-level preflight is not performed by metadata-only assessment (explicit limitation).
5. **Forecast/predictor:** now abstains on unsupported KV metadata and shares the corrected formula; analytical KV remains F16-based and excludes non-KV/sliding-window/MLA-specific state unless explicitly marked as unknown/lower-bound.
6. **Hardware/real-model validation:** ignored real-model/CUDA/staging/benchmark tests were not run; no runtime/hardware behavior change beyond metadata/planning/capability paths was claimed; manual validation **NOT TESTED**.

## 8. Git, branch, remote and Hub state

- **Branch:** `main` (no new branch created); no destructive Git operations.
- **Starting HEAD:** `0b9f38fcc17650a8a9b9d44a089d71708917f921`.
- **N1 code commits:** `5d93e4bda5582ab68890d67f1d513a52b75db517` (initial generic implementation/tests) and `50fb8b0b6f515f39f8895f0936e815a138caccd2` (native `ne[2]` expert-axis alignment and fixture updates).
- **Docs commit:** `9e2a3414188c04a5ddb004471cb68d3ace6a3605` (N1 report/docs index/roadmap) plus the final documentation update commit that adds the forgeCORE audit alignment and commit references; final pushed HEAD is recorded in Hub issue #18 and the Project #6 README. No local absolute model paths or private credentials are committed.
- **Coordination structure:** RAMforge tracking issue #18 / Project item `PVTI_lAHOBCifs84BwXpczhTQl9w`; forgeCORE coordination handoff issue #19 / Project item `PVTI_lAHOBCifs84BwXpczhTQl-w` (provider audit response received `2026-12-20T17:34Z`, issue #8 closed/Done; no forgeCORE changes requested/authorized); shared N1 campaign parent `PVTI_lAHOBCifs84BwXpczhTQmEs`.
- **Cross-repository facts/questions:** provider audit confirmed native MXFP4 17-byte geometry, native `ne[2]` expert-axis convention, layer-0-only platform getters/no per-layer hybrid-state API, no `nemochonk` native support, MXFP4 excluded from validated CUDA expert dtypes and no provider admission/budget/taxonomy API. RAMforge N1 aligns with these facts; provider P1–P4 proposals remain future/unauthorized. N2 provider/native NemoChonk/MXFP4/tokenizer/KV support and any pin adoption remain separate prerequisites.
- **Async readiness unchanged:** bounded async architecture design remains GO WITH PREREQUISITES; async contract implementation, pipeline implementation, real overlap and production readiness remain NO-GO.
