# M1 — N2.3 provider successor consumer review (2026-12-22)

**Mission:** Incremental RAMforge consumer reassessment of the authoritative forgeCORE N2.3 successor candidate and its suitability for a separately authorized production pin adoption, building on the completed N2.2 consumer assessment.
**Recommendation:** **GO WITH PREREQUISITES** — N2.3 remains source/API and ABI compatible with RAMforge and fixes provider defects relevant to paged multi-stream batching and target architecture bounds; adoption requires adjusting the bounded N2.2 migration for N2.3 provenance/hashes and performing a clean native/Cargo rebuild, relink and verification. This review does not authorize or perform adoption.
**Status:** Isolated N2.3 consumer validation complete; production RAMforge baseline remains forgeCORE `55166f98327187c45be245c7b734e90555ab2192` / native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files. **M1 remains In Progress/open** pending explicit production adoption; **M2–M4 remain Blocked**; **M5 complete**; **N3 remains NO-GO, not started, not authorized**.
**Starting RAMforge baseline:** public `main` `910bb0ea1f762813b5fefbafdd1d1cc7993a2064` (N2.2 consumer review closeout; clean; local/origin/public match at review start).
**N2.3 candidate:** forgeCORE public HEAD `8fe14e3df04bad9f980c8dba09a14942056d211e`; implementation `9d11a9ecf10b9112e28b50b476067fc2f183da63`; fast-forward successor `38ee3ed..9d11a9e..8fe14e3`; upstream target unchanged `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`); manifest SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`; **14 patches / 30 changed files**; forgeCORE issue #13 closed/Done `2026-12-22T17:04:28Z` (final comment `https://github.com/NeonMC23/forgeCORE/issues/13#issuecomment-7960003193`).
**Historical candidate:** N2.2 public `38ee3ed907a5759ebffd2df887df0c39eaf4b315` / implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19` / manifest `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15` (not the current review target; prior N2.2 review remains historical).
**Tracking:** RAMforge issue #29 / Project item `PVTI_lAHOBCifs84BwXpczhUEXiw`; existing shared Hub phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` and M1 item `PVTI_lAHOBCifs84BwXpczhT5-S4` updated (not duplicated); M2 `...T5-WE`, M3 `...T5-Yk`, M4 `...T5-bU` remain Blocked; provider N2.3 issue #13 / item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done.
**Manual validation:** **NOT TESTED**.

**Scope/boundaries:** RAMforge-only consumer review and isolated validation. No production RAMforge pin/constants/verifier/runtime/script/documentation-as-adoption change; no forgeCORE/upstream/llama.cpp/ggml edits; no NemoChonk or target-model artifact load/context/tokenizer/inference; no hardware-model or real-model validation; no M2–M4/N3 authorization. Provider implementation, patch authoring and runtime fixture gaps remain owned by forgeCORE/upstream.

---

## 1. Exact candidate provenance and verification

| Item | Verified value / evidence |
|---|---|
| forgeCORE public `main` | `8fe14e3df04bad9f980c8dba09a14942056d211e` (GitHub API and isolated clone HEAD match) |
| Implementation commit | `9d11a9ecf10b9112e28b50b476067fc2f183da63` (`fix(native): harden paged KV batching and architecture bounds`); parent `38ee3ed...` |
| Provenance chain | `38ee3ed` (N2.2 public) → `9d11a9e` (implementation) → `8fe14e3` (evidence/docs); public fast-forward, no history rewrite |
| Upstream pin / tag | `517de4be6d22b2a9d6612a384d8d4520ba519cd5` / exact tag `b13531` (unchanged from N2.2) |
| Native manifest | schema 1, SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`; **14 patches / 30 changed files** |
| Provider issue/Project | forgeCORE #13 CLOSED/Done `2026-12-22T17:04:28Z`, final comment `https://github.com/NeonMC23/forgeCORE/issues/13#issuecomment-7960003193`; Project item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done |
| Provider evidence | `docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/` (`README.md`, `FINAL_REPORT.md`, `FINDINGS_REGISTER.md`, `FIXES_AND_REGRESSIONS.md`, `RISK_ASSESSMENT.md`, `VALIDATION_AND_GIT_STATE.md`, logs, manifest summary) |

**Independent provenance/evidence checks performed:**
- Verified public HEAD via GitHub API and isolated clone; verified ancestry `38ee3ed^` / `8fe14e3^` and implementation diff.
- Verified manifest file SHA-256, schema, upstream target, 14 ordered patches, 30 changed files, and machine-readable `results/native_manifest_summary.json` agreement; all 14 patch hashes and `forge-sys`/manifest summary values matched.
- Applied provider series to a fresh isolated target checkout and ran `hash-check`, `apply`, `verify-applied`, `verify-series`, and `verify-native-pin.sh`: all exit 0; all 30 applied files match manifest hashes; 30 modified / 0 untracked files. Applied `src/llama-kv-cache.cpp` SHA-256 `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc` matches the N2.3 provider record.
- Verified provider logs independently by parsing them: CPU workspace **547 passed / 0 failed / 78 ignored** (69 summaries) under both MSRV Rust 1.88.0 and the CUDA build; `forge-sys` **13/13**, `paged_kv_execution` **10/10**, `context` unit tests **9/9** (in addition to an initial 1-test invocation summary); RTX 3050 hardware suites **44/44** (Qwen2.5 model-env test filtered/skipped); mixed CUDA parity output `mixed0_diff=0.000000007`, `mixed1_diff=0.000000007`.
- Checked provider docs/evidence against actual candidate: no contradictory code/manifest claim found. The evidence `FINAL_REPORT.md` refers to the docs-commit SHA through the issue #13 final comment; the public HEAD and issue #13 comment both identify `8fe14e3...`, matching the review target.

---

## 2. N2.2 → N2.3 changes relevant to RAMforge

Implementation diff is confined to internal provider code, tests and patch series; all other changes are docs/evidence.

| Area | N2.2 → N2.3 change | RAMforge impact |
|---|---|---|
| Native patch 0006 | Content change by one line in `src/llama-kv-cache.cpp::init_batch`: splitter selection from `(paged || n_stream == 1) ? split_simple : ...` to `n_stream == 1 ? split_simple : ...`; target `split_equal` now used for multi-stream paged contexts. | **Provider defect fix (FC-N23-01).** Corrects abort on mixed multi-sequence paged batches; no public API/constraint added. Consumer path traced in §3. |
| Patches 0007, 0008, 0011 | Only changed git blob index line for `src/llama-kv-cache.cpp`; no semantic content change. | No consumer API/behavior change. Manifest/series hashes change; verifier must use new critical source hash. |
| Other patches 0001–0005, 0009, 0010, 0012–0014 | Byte-identical to N2.2. | No change. Manifest SHA changes globally because 0006–0008/0011 hashes changed. |
| `crates/forge-core/src/context.rs` | Private `uses_dsv4_memory_class` matches `"deepseek4"` and `"deepseek41"`; private `resolved_kv_unified` caches native-effective unified mode for `hy_v4_flash` when split requested with `n_seq_max > 1`; two pure unit tests added. No public signature/field/constant change. | Internal bounds/facts alignment; no RAMforge API adaptation. Architecture impact in §4. |
| `crates/forge-core/src/memory.rs` | Documentation/comments updated for DSV4/V4.1/effectively unified bounds; no `pub` API change. | None; existing `seq_limit` behavior preserved. |
| `crates/forge-sys/src/lib.rs` | Comment-only update (3 additions / 2 deletions) for `deepseek4`/`deepseek41`/`hy_v4_flash`; no layout/FFI change. | Raw ABI/layout unchanged; provider `forge-sys` 13/13 remains applicable. |
| Provider tests | Added CPU `multi_sequence_mixed_batch_matches_contiguous` (split/unified, 3 unequal sequences, interleaved continuations, state/cleanup checks); added mixed continuation parity assertions to CUDA hardware test. | Regression proof is provider-level; RAMforge model-dependent tests remain unexecuted/unclaimed. |
| Docs/evidence | New N2.3 evidence set, changelog/current docs, manifest summary. | Reviewed; no RAMforge code change. |

**Public API/ABI verification:** no added/removed/changed `pub` Rust item in the N2.2→N2.3 source diff; no C ABI declaration or layout change; `forge-sys` diff comments only; versions/contracts unchanged. Provider reports `forge-sys` 13/13. N2.3 changes native patch content and manifest hash, so it is a new candidate for consumer pin/verifier purposes, not merely a docs-only successor.

---

## 3. Paged-KV and multi-sequence consumer compatibility

### 3.1 Provider defect corrected by N2.3

FC-N23-01 (provider-confirmed P0) was an N2.2-adapted native defect: for a paged context with `n_seq_max > 1`, `llama_kv_cache::init_batch` selected `split_simple` for any batch. A batch interleaving tokens from multiple sequences reached `llama_kv_cache::find_slot`'s per-stream assertion (`GGML_ASSERT(ubatch.seq_id[s*n_tokens][0] == seq_id)`) and aborted the process. Provider probe reproduced SIGABRT before the fix and parity after. N2.3 selects `split_simple` only when `n_stream == 1`; multi-stream paged contexts use target `split_equal`, the same grouping already used for ordinary non-paged multi-stream contexts. In target source, `llama_kv_cache` initializes `n_stream = unified ? 1 : n_seq_max` (asserting `n_stream == 1 || n_stream == n_seq_max`), so non-unified paged contexts with `n_seq_max > 1` now use per-sequence-set grouping for all batches, including single-sequence batches. Provider CPU test covers split and unified caches, three unequal sequence lengths, interleaved prefill, mixed continuation, per-token logits, native token-write counts and teardown; provider CUDA hardware regression adds mixed two-sequence continuation parity.

### 3.2 RAMforge consumer path trace

1. **Paged-KV configuration/context creation:** `InferenceService::with_cuda_paged_kv` attaches `CudaPagedKvConfig` (fails closed on conflicting native KV snapshot cache). `InferenceService::create_session` opens `ForgeCoreContextOptions` with the plan's effective `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, `kv_unified`, KV dtypes, flash attention and `paged_kv = cuda_paged_kv_config.is_some()`. ForgeCore/Context forwards these to native `ContextOptions` without private FFI access. RAMforge `CudaPagedKv` preflight supports only `llama`, `qwen2`, `qwen2moe`, rejects quantized KV and unsupported attention layouts/geometry, and contracts `with_cuda_paged_kv` to full-GPU plans, matching native paged restrictions.
2. **Batch construction and sequence assignment:** Dedicated CUDA paged-KV operations use `ForgeCoreSession::decode_sequence_tokens(tokens, position, sequence)`, which builds a `BatchBuilder` with `push_on_sequences(..., &[sequence], ...)` — one sequence id per batch. `cuda_paged_kv_bench` interleaves sequences via separate `cuda_paged_kv_decode_sequence` calls, so those operations do not place multiple sequences in one batch. RAMforge's generic multi-sequence paths (`ForgeCoreSession::decode_multi_sequence`, `decode_continuous_steps`; `InferenceService::{sequence_probe, sequence_generation_probe, batched_generate, continuous_generate}`) do construct one batch containing several sequence ids via `push_on_sequences`; because a session opened with `paged_kv = true` is still a `ForgeCoreSession`, using those generic methods on a paged context would have exercised the N2.2 native defect. N2.3's provider fix corrects that native behavior.
3. **Multi-sequence/multi-stream assumptions:** RAMforge validates requested/effective `n_seq_max`, batch limits, and sequence ids before native calls; M5 effective-configuration checks validate native `n_ctx`, `n_ctx_seq`, `n_seq_max`, `n_batch`, `n_ubatch` before execution. N2.3 does not change these getters, fields or limits. `split_equal` partitions multi-stream paged batches into sequence-set ubatches within native `n_ubatch`; this is target multi-stream behavior and does not introduce a new RAMforge-visible limit or require a different batch API. Provider's mixed test covers unequal lengths/interleaved order and returned logits aligned in original batch order.
4. **Native execution/completion/cleanup:** RAMforge still owns sequence/block policy, device-budget and ownership tracking, COW/fork orchestration, synchronization and cleanup; forgeCORE/native owns the decode/ubatch splitter. The splitter fix removes the native abort path; existing decode error mapping (`ForgeCoreAdapterError::Decode`/`ServiceError`), sequence isolation on failure, and cleanup paths are unchanged. No new resource ownership or failure semantics were introduced by N2.3.
5. **Error handling:** The N2.2 defect manifested as a native process abort rather than a recoverable Rust error; N2.3 fixes it at the provider boundary. No RAMforge-side error suppression or fallback is added; unsupported paged architectures/formats remain explicit rejections.

**Finding:** N2.3 corrects a provider defect (FC-N23-01); it does **not** add a new constraint or require a RAMforge runtime adaptation. RAMforge's dedicated CUDA paged manager already uses single-sequence batches and remains compatible; RAMforge's generic mixed-sequence batch builders benefit from the provider fix if used on a paged context. This conclusion is based on source-path tracing plus provider CPU/CUDA fixture evidence, not on a RAMforge real-model execution (none was run). A RAMforge-level mixed-sequence paged fixture test would be a useful future coverage addition if that mode becomes a claimed product path; it is not required for pin adoption.

---

## 4. DeepSeek41 and HyV4Flash compatibility

### 4.1 DeepSeek41 (`deepseek41`)

- **Provider change (FC-N23-02):** target `deepseek41` inherits `llama_model_deepseek4` / `llama_kv_cache_dsv4` strict per-sequence memory bounds. N2.3 adds private exact-match `uses_dsv4_memory_class("deepseek4" | "deepseek41")` so `Context::decode`, `Memory::seq_limit`, state export/restore and the paged copy-bridge rejection use the strict `n_seq_max` bound even when unified. No public API change. Provider has no `deepseek41` fixture/runtime execution (FC-N23-05 deferred; unit/source only).
- **RAMforge existing classification:** `support::ARCHITECTURES` contains no `deepseek4` or `deepseek41` entry; `architecture_capability` returns `None`, so `model_execution_support` reports `legacy_run = NotYet`, `forgecore_run = NotYet`; CLI warns that no RAMforge-validated forgeCORE evidence exists and the request is delegated to pinned llama.cpp and may fail; `execution_intel` preflight marks architecture support unsupported when `forgecore_execution_supported` is false. CUDA paged-KV preflight rejects any architecture other than `llama`/`qwen2`/`qwen2moe`. RuntimePlan rejects mismatched K/V cache types for any architecture name containing `deepseek`.
- **KV/memory classification:** `kv_intel/architecture.rs` already marks architectures containing `deepseek2`, `deepseek_v4`, or `deepseek4` as `mla_like` (so `deepseek41` matches via `contains("deepseek4")`). MLA-like KV estimates are labeled estimates/lower-bound with an assumption to prefer native context readback; paged-KV MLA/unsupported layouts remain rejected. The substring check is broader than provider's exact match for near-miss names, but it only drives conservative MLA-like estimation/annotation, not execution support. Missing/zero per-layer KV metadata or non-KV state remains explicit unknown data (bounded CPU admission rejects `RequiredResourcesUnknown`).
- **Consumer result:** provider detection aligns internal bounds with target; RAMforge's explicit unregistered/unsupported classification and fail-closed paged/validation paths remain intact. **No RAMforge change required and no execution support claimed for `deepseek41`.** Runtime behavior remains untested at provider and consumer levels.

### 4.2 HyV4Flash (`hy_v4_flash`)

- **Provider change (FC-N23-03):** target forces `kv_unified = true` for `hy_v4_flash` when requested split and `n_seq_max > 1`. N2.3 caches effective unified mode via private `resolved_kv_unified(requested, architecture, n_seq_max)` in `Context.kv_unified`, while still passing the caller's request to native. This fixes Rust-side sequence-bound/mode-fact mismatches. No public API/field change; provider has no `hy_v4_flash` fixture/runtime execution (FC-N23-05 deferred; unit/source only).
- **RAMforge consumption:** `InferenceService` passes requested `kv_unified`, `n_seq_max`, `n_ctx`, batch settings through `ForgeCoreContextOptions`; `ForgeCoreSession::effective_context_configuration` exposes requested `ForgeCoreContextOptions` plus native readbacks for effective `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, threads; it does not expose an independent effective `kv_unified` field, so there is no stale consumer readback claim. RAMforge's KV estimator defaults to `PerSequence` allocation (`allocated_context_tokens_checked`); for `n_seq_max > 1` this is conservative relative to unified storage rather than optimistic. The native KV snapshot cache key records requested `kv_unified`, conservatively separating requested-split/requested-unified cache entries; it does not reuse incompatible entries.
- **RAMforge architecture classification:** `support::ARCHITECTURES` has no `hy_v4_flash` entry (execution support remains explicit `NotYet`; CLI warns delegation may fail; `execution_intel` preflight marks unsupported). `model_architecture` generically captures `hy_v4_flash.attention.indexer.*` and `*.ssm.*` metadata as `non_kv_state` and records limitations; bounded CPU admission treats non-KV state bytes as `Unknown` and rejects `RequiredResourcesUnknown` rather than zeroing them. `kv_intel` has no `hy_v4_flash`-specific rule; any generic estimate remains marked `Estimated` with assumptions and execution is not claimed. CUDA paged-KV rejects it as unsupported architecture, matching native paged restriction.
- **Consumer result:** provider fix corrects internal effective-mode consistency for a target architecture RAMforge does not register/claim; RAMforge's fail-closed architecture/unknown-state policy remains explicit. **No RAMforge change required and no execution support claimed for `hy_v4_flash`.** Runtime behavior remains untested at provider and consumer levels.

**Overall architecture/KV verdict:** Provider N2.3 changes do not expose a new incorrect RAMforge assumption. Existing unregistered architectures remain explicit (`NotYet` / unsupported preflight / CLI warning), MLA-like estimates remain lower-bound/estimated, non-KV/indexer metadata and missing KV facts remain unknown, and paged-KV rejects unsupported architectures. Neither `deepseek41` nor `hy_v4_flash` receives RAMforge execution support from this review.

---

## 5. Updated consumer migration requirements

The N2.2 seven-file migration remains structurally applicable but **must be adjusted for N2.3**; it is not automatically valid because the forgeCORE revision, manifest, patch hashes and applied `llama-kv-cache.cpp` content changed.

| Migration file | N2.2 migration | N2.3 adjustment |
|---|---|---|
| `Cargo.toml` | pin `38ee3ed...` | pin **`8fe14e3df04bad9f980c8dba09a14942056d211e`** (full 40-char SHA; no local patch) |
| `Cargo.lock` | `38ee3ed`×3 source entries (6 string occurrences) | `8fe14e3`×3 entries (6 occurrences); regenerate/review only forgeCORE packages |
| `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs` | `EXPECTED_FORGECORE_REV = 38ee3ed...` | `EXPECTED_FORGECORE_REV = 8fe14e3...` |
| `crates/ramforge-runtime/src/gpu_runtime.rs` | native pin `517de4be...`; forge rev `38ee3ed...`; CUDA ref digest | `R12_4_NATIVE_UPSTREAM_PIN` remains `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; `R12_4_FORGECORE_REV` → `8fe14e3...`; `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256` → canonical N2.3 build's actual CUDA digest (independent review build: `d91db2cf72fb4d787f785ba81adc266cd2d0177b982c6ce4e192c5493dba5479`; the N2.2 artifact digest is not valid for N2.3); update 14-patch comment as needed |
| `crates/ramforge-runtime/src/runtime_intel/residency.rs` | native pin `517de4be...` | same target pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; if starting from production `v0.5.0`, update as part adoption |
| `scripts/verify-native-r124.sh` | b13531, 14/30, SONAMEs `.so.1.2.0`/`.so.1.3.0`, critical N2.2 hashes, patch 0014 hash, placeholder digest | Keep b13531/14/30/SONAMEs/patch 0014 `7e4f4480...`; **replace `src/llama-kv-cache.cpp` expected hash `388fb53c...` with `19d87fce...`**; record/align manifest SHA `65a4b14b...` in comments/verification; set CUDA reference digest to canonical N2.3 build digest. N2.2-migrated verifier fails on N2.3 source hash (observed). |
| `scripts/test.sh` | b13531 / 14-patch message + `FORGE_LLAMA_BUILD_DIR` handling | No further N2.3 change needed beyond N2.2 migration. |
| Current-reference docs | pin/series/SONAME/reference-digest updates | Update active docs to `8fe14e3` and N2.3 manifest/critical hash/artifact digest at adoption; N2.2/N2.3 review documents remain historical. |

**Unchanged under N2.3:** native target/tag, 14-patch/30-file counts, patch order, SONAMEs (`.so.1.2.0`/`.so.1.3.0`), `forge-sys` raw ABI/layout (13/13), required native procedure symbols (7/7), public `forge-core` API/contracts, Cargo dependency shape, native build scripts/env handling. **Still required on adoption:** clean native CPU/CUDA rebuild from target `517de4be...` + manifest `65a4b14b...`, clean Cargo rebuild/relink (native patch 0006 changes `libllama`), update canonical CUDA digest/verifier, and rerun check/full non-model tests/verifier. No RAMforge runtime logic or API change is required.

---

## 6. Isolated build, link and test evidence

Environment: fresh N2.3 isolated root (separate from the preserved N2.2 isolated root; no artifact mixing), with candidate forgeCORE clone at `8fe14e3`, native source at exact target `517de4be...` + manifest patches, and RAMforge clone at production `910bb0ea...` (pin/lock changed only in isolated clone).

### 6.1 Native manifest and builds

| Check | Command/configuration | Result |
|---|---|---|
| Manifest hash/apply/replay/pin | provider `native_patches.py` `hash-check`/`apply`/`verify-applied`/`verify-series` and `verify-native-pin.sh` on isolated target | **exit 0**; 14 patches / 30 files; applied `llama-kv-cache.cpp` `19d87fce...`; 30 modified / 0 untracked |
| Independent CPU native build | clean isolated CMake `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, tests/examples/tools/server/app off, `-j4` | **exit 0**; `build/bin/libllama.so.1.2.0` SHA-256 `b5474f6e7b6fd044b95a0b3d1b66908aadeebcc34f96a435d7abce2d73cc6dfb` (other CPU libs: `libggml.so.1.3.0` `bdb4e33b...`, `libggml-cpu.so.1.3.0` `0140575c...`, `libggml-base.so.1.3.0` `3b30bb91...`); other libs present |
| Independent CUDA native build | clean isolated CMake `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`, `CMAKE_CUDA_ARCHITECTURES=86-real`, cached CUDA 13.5.37, `-j4` | **exit 0**; `libggml-cuda.so.1.3.0` SHA-256 `d91db2cf72fb4d787f785ba81adc266cd2d0177b982c6ce4e192c5493dba5479`; required R12.2–R12.4 symbols **7/7 present** by `nm -D`; `cuobjdump --list-elf` reports 172 sm_86 ELF entries; CUDA `libllama.so.1.2.0` SHA-256 `c56d7d5c...`, `libggml.so.1.3.0` `d9cfe2ce...`, `libggml-cpu.so.1.3.0` `a8ded49a...`, `libggml-base.so.1.3.0` `3b30bb91...` |

### 6.2 RAMforge isolated compile/test and migration validation

| Check | Result |
|---|---|
| Pin/lock-only `cargo fetch --locked` | **exit 0** (fetched `8fe14e3`) |
| Pin/lock-only `cargo check --workspace --all-targets --locked` | **exit 0** (pre-existing warnings only) |
| Pin/lock-only workspace tests before migration (`--lib --tests --no-fail-fast`) | 44 targets; **1,313 passed / 1 failed / 138 ignored**; sole failure hardcoded `EXPECTED_FORGECORE_REV` (`forgecore_dependency_contract.rs:54`); no behavioral/API failure |
| N2.2-migrated verifier against N2.3 native source | **exit 1** — source hash mismatch for `src/llama-kv-cache.cpp`: got `19d87fce...`, expected N2.2 `388fb53c...`; confirms migration must be adjusted for N2.3 |
| N2.3-adjusted migration (isolated only) through migrated `scripts/test.sh` on CPU | **exit 0**; 44 targets; **1,314 passed / 0 failed / 138 ignored** |
| N2.3-adjusted migration full verifier (`--skip-cuda`, then full independent CPU+CUDA) | CPU-only verification **exit 0** (pin, 30 files, five source hashes including N2.3 `llama-kv-cache.cpp`, CPU libs); full independent CUDA verification **exit 0** (CUDA artifact SHA-256 `d91db2cf72fb4d787f785ba81adc266cd2d0177b982c6ce4e192c5493dba5479`, 7 required symbols verified) |
| N2.3-adjusted migration workspace tests linked against independent CUDA build (`FORGE_LLAMA_BUILD_DIR=build-cuda`, clean target dir) | **exit 0**; 44 targets; **1,314 passed / 0 failed / 138 ignored**; no undefined-symbol or shared-library load error |
| Focused non-model tests (bounded CPU, dependency contract, paged-KV config/validation, architecture/KV/planning) | lib `cuda_paged_kv` filter **11 passed / 0 failed**; `kv_intel` **23/0**; `runtime_plan` **8/0**; `bounded_cpu_foundations` **5/0**; `forgecore_dependency_contract` **2/0** |
| Independent provider pure checks against independent N2.3 CPU build | `forge-core --lib context::tests::` **9 passed / 0 failed** (new helper tests included; quarantine test spawns a tiny-llama child check); `forge-sys --lib` **13 passed / 0 failed** |
| Plain `cargo clippy --workspace --all-targets --locked` | **exit 0** with pre-existing warnings only (no `-D warnings` claim); strict `-D warnings` not claimed (pre-existing RAMforge lint classes remain outside N2.3) |

138 model/cgroup/manual RAMforge tests remain ignored/unexecuted; no model load, tokenizer execution, inference, or hardware-model validation occurred. Provider N2.3 fixture/hardware evidence is reused at provider scope only; no independent RTX model-level execution is claimed.

---

## 7. Compatibility classification and remaining unknowns

| Area | Classification | Finding |
|---|---|---|
| Static/source API | **Compatible** | No public Rust API/C ABI/contract changes N2.2→N2.3; provider internal fixes; independent source diff verified. |
| Compilation/linking | **Compatible** | Isolated build/link against N2.3 CPU and CUDA artifacts (results in §6). |
| Non-model workspace tests | **Requires Migration** | N2.2 migration remains valid after N2.3 pin/rev/hash updates; no runtime logic change; test results §6. |
| Native verifier/toolchain metadata | **Requires Migration** | N2.2-migrated verifier fails on changed `llama-kv-cache.cpp` hash; N2.3-adjusted verifier passes; manifest SHA and canonical CUDA digest must be recorded. |
| Provider fixture/hardware validation | **Compatible at provider scope (reused, not independently repeated)** | Provider CPU 547/0/78, forge-sys 13/13, paged_kv_execution 10/10, context 9/9, RTX 3050 hardware 44/44 (Qwen2.5 skipped), mixed parity `7e-9`. This is fixture/contract-level evidence only, not NemoChonk/real-model validation. |
| RAMforge hardware/CUDA model paths | **Untested** | RAMforge CUDA/model tests are ignored/model-env dependent; none executed. CUDA-linked non-model workspace suite validated linkage only. |
| Real-model / NemoChonk / tokenizer / state validation | **Untested / Inconclusive** | No target/NemoChonk load/context/tokenizer/inference; `deepseek41` and `hy_v4_flash` runtime fixtures unavailable/untested (provider FC-N23-05); M2–M4 Blocked; N3 NO-GO. |
| DeepSeek41/HyV4Flash consumer behavior | **Untested / explicit fail-closed classification** | RAMforge has no execution-registry entry; CLI/preflight explicit unsupported; paged-KV rejects; KV estimates remain estimated/lower-bound/unknown-handled. No execution support claimed. |
| Provider runtime gaps | **Recorded provider limitations** | FC-N23-05 (`deepseek41`/`hy_v4_flash` no fixtures), FC-N23-06 paged table lifecycle design note, FC-N23-07 inconclusive cleanup status, FC-N23-08 untested multi-GPU placement, FC-N23-09 real-model/manual/manual boundaries; no new provider defect or contract ambiguity requiring RAMforge handoff identified. |

**Provider handoff:** none required. N2.3 evidence, manifest, logs and source agree; no correction/clarification request identified. `deepseek41`/`hy_v4_flash` runtime fixture validation remains a separately authorized future scope, not a consumer adoption blocker for existing supported architectures.

---

## 8. Recommendation and prerequisites

**Recommendation: GO WITH PREREQUISITES** for a separately authorized RAMforge production pin-adoption change from the production baseline to forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e` / native target `517de4be...` (`b13531`) + N2.3 manifest `65a4b14b...` (14 patches / 30 files).

N2.3 is a provider assurance successor: it fixes the confirmed paged multi-stream native splitter abort and aligns internal Rust bounds for `deepseek41` and `hy_v4_flash` without changing the public API/ABI/contracts. RAMforge's consumer path is compatible, and BOTH architecture additions remain explicitly unregistered/untested rather than optimistically claimed. The N2.2 bounded migration remains the right migration shape, with N2.3-specific revision, source-hash, manifest and CUDA-digest adjustments.

**Prerequisites before adoption/M1 closure:**
1. Explicit separate authorization to adopt the N2.3 pin/native baseline; production remains unchanged until then.
2. Apply the adjusted bounded migration (§5) in RAMforge in one coherent commit: pin/lock to `8fe14e3`, `EXPECTED_FORGECORE_REV`, `R12_4_FORGECORE_REV`, `R12_4_NATIVE_UPSTREAM_PIN`, `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256`, `residency.rs` native pin, `verify-native-r124.sh` N2.3 `llama-kv-cache.cpp` hash + manifest/CUDA metadata, `scripts/test.sh`, and current-reference docs.
3. Clean native CPU/CUDA rebuild from exact target `517de4be...` + N2.3 manifest, verify manifest/patch hashes, record actual canonical artifact digests and required symbols; clean Cargo rebuild/relink (`libllama` changed); run check/full non-model tests/plain Clippy/migrated verifier (CPU and full CUDA).
4. Keep M1 In Progress/open until the adoption change lands; keep M2–M4 Blocked and N3 NO-GO. Any future claim of mixed-sequence paged behavior through RAMforge generic batch APIs, or `deepseek41`/`hy_v4_flash` execution, requires separate authorized fixture/model validation; no such claim is made here.

---

## 9. Coordination, Git and Hub state

- **RAMforge issue #29** (`https://github.com/NeonMC23/RAMforge/issues/29`, Project item `PVTI_lAHOBCifs84BwXpczhUEXiw`) records this N2.3 consumer review; issue is closed/Done for the review scope after publication, and the final comment/readback is recorded in the issue/Hub.
- **Shared Hub phase:** existing `PVTI_lAHOBCifs84BwXpczhT5-Ps` remains **In Progress**; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` remains **In Progress**; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE`, M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk`, M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` remain **Blocked**; existing phase/M1 (and M2–M4) bodies updated with this N2.3 review; no duplicate campaign/phase created. N2.2 remains historical; N2.3 is the current review target.
- **Provider authority:** forgeCORE N2.3 issue #13 closed/Done `2026-12-22T17:04:28Z` (final comment `https://github.com/NeonMC23/forgeCORE/issues/13#issuecomment-7960003193`; Project item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done). No provider clarification/correction or handoff was needed; no provider issue/comment was created by this review.
- **Git/publication:** RAMforge production branch `main`, base `910bb0ea1f762813b5fefbafdd1d1cc7993a2064`; this review adds docs only (N2.3 report, docs index, roadmap, and N2.2/M1 addenda); docs commit containing this report and closeout readback recorded in RAMforge issue #29 and Hub; local/origin/public match, clean worktree; production code, dependencies, pin, native baseline, scripts and runtime are unchanged. **Manual validation: NOT TESTED.**

- Isolated environment retained only as local validation trace under an isolated root; no production checkout contamination and no N2.2/N2.3 artifact mixing.
- Production RAMforge runtime/pin/native/verifier/scripts remain unchanged from `910bb0ea1f762813b5fefbafdd1d1cc7993a2064`; docs-only review commit containing this report is recorded in RAMforge issue #29/Hub.
- **Manual validation: NOT TESTED.**


---

## 10. Production adoption addendum (2026-12-23)

The reviewed N2.3 candidate was subsequently adopted into RAMforge production under explicit authorization: forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e` / native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + N2.3 manifest `65a4b14b...` (14 patches / 30 files); canonical production CUDA digest `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`; clean CPU/CUDA builds, full verifier, production relink, CPU/CUDA-linked workspace **1,314/0/138** and focused/ABI checks passed. **M1 production adoption complete/closed**; NemoChonk readiness assessment **~34%** (range 28–40%; end-to-end execution gates blocked); M2–M4 remain Blocked and N3 NO-GO. Full adoption and readiness report: [`../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md`](../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md) (RAMforge issue #30 / item `PVTI_lAHOBCifs84BwXpczhUEpmE`). No NemoChonk execution; manual validation NOT TESTED. This addendum does not rewrite the review findings above.
