# M1 — N2.2 provider delivery watch & consumer reassessment (2026-12-22)

**Mission:** RAMforge consumer review of the published forgeCORE N2.2 native baseline advancement / patch reconciliation delivery; determine whether M1 can advance and whether M2–M4 can legitimately proceed.
**Status:** **N2.2 substantive provider evidence published and reviewed; provider migration evidence accepted at provider/native baseline and source-contract level; M1 remains In Progress/open** pending a separately scoped RAMforge pin-adoption/rebuild/relink consumer integration verification and target-model validation. **M2–M4 remain Blocked; M5 complete; N3 remains NO-GO, not started, not authorized.**
**Starting RAMforge baseline:** public `main` `d2a1a702c7eb762f2cd4d49e00c3b895cc3ec9ab` (M1 follow-up tracking docs; M1–M4 baseline `2003dc3`; M5 code `56af2c6`); provider pin forgeCORE `55166f98327187c45be245c7b734e90555ab2192`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files.
**Provider evidence observed:** forgeCORE public `main` `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (evidence/docs commit), implementation commit `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`, base `1e6b48cae17ba39f250aabd33cd73c0039da6dd7`; fast-forward `1e6b48c..8e2667b..38ee3ed`. N2.2 issue #12 closed/Done `2026-12-22T15:27:34Z` (final report comment `https://github.com/NeonMC23/forgeCORE/issues/12#issuecomment-7956718930`), Project item `PVTI_lAHOBCifs84BwXpczhT57vg` Done. Upstream target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`); manifest SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`; **14 patches / 30 changed files**.
**RAMforge tracking record:** issue #27 / Project item `PVTI_lAHOBCifs84BwXpczhT8PCo`; shared Hub phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` Blocked; M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` Blocked; M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` Blocked.
**Manual validation:** **NOT TESTED**.

**Scope/boundaries:** RAMforge-only consumer review/coordination/documentation. No RAMforge runtime/provider-pin/native-patch change; no forgeCORE/llama.cpp/ggml/forge-sys/patch edit; no NemoChonk artifact access/load, context creation, tokenizer execution, inference, CUDA/hardware validation or M2–M4/N3 authorization. Provider implementation/decisions remain owned by forgeCORE/upstream.

---

## 1. Exact observed state and newly published provider evidence

| Item | Observed value |
|---|---|
| RAMforge public `main` at review start | `d2a1a702c7eb762f2cd4d49e00c3b895cc3ec9ab` (clean; local/origin/public match) |
| RAMforge provider pin / native | forgeCORE `55166f98327187c45be245c7b734e90555ab2192`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files (unchanged) |
| forgeCORE public `main` / implementation | `38ee3ed907a5759ebffd2df887df0c39eaf4b315` / `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`; base `1e6b48c`; public fast-forward `1e6b48c..8e2667b..38ee3ed` |
| forgeCORE N2.2 issue #12 | CLOSED/Done `2026-12-22T15:27:34Z`; final comment `https://github.com/NeonMC23/forgeCORE/issues/12#issuecomment-7956718930`; Project item `PVTI_lAHOBCifs84BwXpczhT57vg` Done |
| N2.2 target / manifest | upstream `517de4be6d22b2a9d6612a384d8d4520ba519cd5` tag `b13531`; manifest schema 1 SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`; 14 ordered patches / 30 changed files |
| N2.2 evidence set | `forgeCORE/docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/` (`README.md`, `FINAL_REPORT.md`, `PATCH_RECONCILIATION_MATRIX.md`, `ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`, `VALIDATION_AND_GIT_STATE.md`, logs, `results/native_manifest_summary.json`) |
| Compatible docs updates | `docs/API_COMPATIBILITY.md`, `docs/NATIVE.md`, `CHANGELOG.md`, `docs/PROJECT_STATE.md`, etc. state public `forge-core` API/contracts unchanged and raw `forge-sys` mirrors updated |

**Newly published evidence (provider claims verified against public files/logs):**

- **Migration/traceability:** all 14 patches semantically re-authored and apply cleanly in manifest order to exact target; clean byte-identical replay, patch hashes and 30 applied-file hashes verified; `verify-native-pin.sh` passes. Patch matrix records every patch's disposition and retired/replaced obsolete hunks (`iqp.cpp` removed upstream with stock/tiled/repack hooks; duplicate `llama_file::path` retired; old `ops.cpp`/`common.cuh` hunks replaced by target custom/internal-op/split-context paths; 0006 context-construction paged-KV guard for model-class `create_memory` overrides; internal paged-KV state bridge handles target `n_rot_k`/`n_rot_v`). No patch silently dropped.
- **ABI / `forge-sys`:** clean target headers/patched build; build-script symbol scan + C ABI probe/assertions pass; layout tests **13/13**; `forge-sys` lib tests 13/13. Raw mirrors updated for `llama_context_params` 168→184 (`defrag_thold` removed; `moe_cache_size@112`, `moe_cache_cpu_share@120`; forge `paged_kv@176` appended), `ggml_backend_dev_caps` 5→6 bytes (`fast_async_host_input@5`). `ContextOptions` does not expose `moe_cache_*` (defaults 0). Public `forge-core` Rust API/contracts/versions reported unchanged; crate version 0.1.0 / MSRV 1.88.0.
- **CPU builds/regression:** clean unpatched target CPU configure/build passes; clean patched CPU build passes; workspace CPU tests **544 passed / 0 failed / 78 ignored** across 69 test binaries (verified from published `workspace_cpu_tests.log`); same **544/0/78** under CUDA build; strict fmt/Clippy (`-D warnings`)/rustdoc (`-D warnings`) pass under Rust 1.100.1.
- **CUDA build/hardware evidence:** clean CUDA 13.5.37 configure/build (`86-real`, CUDA FA/graphs) passes; RTX 3050 hardware fixture suites **44/44** pass (staging 11/11, gpu_foundation_cuda 7/7, CUDA native 26/26 incl. dense/expert/expert-demand/async/deferred-release/paged-KV ownership/paged-KV 5/5 applicable; Qwen2.5 model-env test skipped). Hardware validation is fixture/contract level only.
- **Docs/hygiene:** 638 relative links in 133 files, 0 missing; diff check clean excluding patch payload lines; publication verified at `38ee3ed`.
- **Explicit limits/non-claims:** no NemoChonk/real model artifact access/load/context/tokenizer/inference; **no target-model validation**; manual validation NOT TESTED; no hardware fault injection/live cancellation/async overlap; target-only new models/features beyond committed fixtures not exercised; Qwen2.5 model-env skipped. Published workspace CPU logs contain **0 occurrences** of `nemochonk`/`tekken-num3`, so provider build/test evidence does not include NemoChonk runtime recognition/construction/execution.

**Evidence classification:** published design (N2.1) → implemented/migrated (N2.2 commit `8e2667b`) → compiled clean CPU/CUDA target builds → automated fixture/contract tests (CPU 544/0/78; CUDA contract 44/44) → **target-model validation not performed; hardware model validation not performed; manual validation not performed**.

---

## 2. RAMforge consumer compatibility findings

Independent read-only inspection of public forgeCORE `38ee3ed` source and docs plus provider evidence:

| Consumer contract area | Finding | Status |
|---|---|---|
| **Public `forge-core` API/contracts** | Provider docs/CHANGELOG report no public Rust API, `ContextOptions`/`ModelOptions` fields, contract-version constants, C wrapper names/semantic or crate version changed. Independent source comparison: `model.rs`, `batch.rs`, `residency.rs`, `memory.rs` are byte-identical to pinned `55166f9`; `context.rs` public bounded signatures still present; public struct/enum/constant counts match; `ContextOptions` and `ModelOptions` fields preserved. | **Compatible at source/API level; no public API contract mismatch found.** |
| **Bounded CPU provider surface** | Required APIs remain present at `38ee3ed`: `ModelLoadMode::MmapNoPrefetch`/native load mode 5, `ModelOptions::without_cpu_weight_repacking` / `use_extra_bufts` path, `Model::tensor_storage`/`tensor_mappings`/`effective_gpu_layers`, `Context::{n_ctx,n_ctx_seq,n_batch,n_ubatch,n_seq_max,memory_breakdown,synchronize,lifetime_state,decode,logits,state_size}`, `BatchBuilder`/`Batch`, `release_mapping_pages`/`release_tensor_pages`, residency contract v1 constants/versions. | **Present/preserved; target live behavior for RAMforge path not yet consumed/tested by RAMforge.** |
| **Effective context/batch/sequence/logits** | Public getters/options unchanged; target `n_ctx` still padded to 256 (consistent with existing RAMforge M5 effective-config enforcement), `ContextOptions` unchanged; provider CPU/CUDA tests include context/batch/decode/lifecycle suites at fixture level. No target NemoChonk live effective readback/logits test. | **Contract preserved; live target NemoChonk validation remains M2/M4/N3.** |
| **Memory reporting / lifecycle / cleanup** | Public `memory_breakdown`/`state_size`/lifetime/release semantics reported preserved; target paged-KV state format handled internally; no public API change. N2.2 adds context-construction guard and keeps explicit unsupported-configuration rejections. No real-model memory/lifecycle measurement. | **Contract preserved at source/API level; target measured residency/memory/cleanup remains M2.** |
| **Raw ABI / dependency integration** | `forge-sys` raw mirrors/probe/layout changed internally (context params 184, dev caps 6, 13/13 layout tests) and require clean rebuild/relink; RAMforge does not directly bind `forge-sys`, consumes safe `forge-core` via immutable pin. Pin adoption requires clean target native rebuild/relink plus updated native verifier/manifest and `EXPECTED_FORGECORE_REV`/lockfile changes. | **Compatible at public API level; consumer integration change required before pin adoption/M1 closure.** |
| **Tokenizer / M4** | Target upstream includes `tekken-num3` pre-tokenizer/regex/Unicode fixes; provider build/tests do not include NemoChonk/tokenizer runtime validation (0 `tekken-num3` occurrences in workspace logs). Public `forge-core` tokenizer API unchanged. | **Source/base inclusion only; target tokenizer load/encode/decode/parity remains M4.** |
| **Memory/state facts M3** | `state_size` remains serialization-only; provider does not add per-layer state API; N2.2 target `create_memory`/hybrid memory changes not measured. | **Authoritative state facts remain absent; M3 Blocked.** |
| **CUDA / optional features** | Provider reports CUDA contract/hardware fixture suites pass and public CUDA contracts unchanged; RAMforge bounded CPU N3 does not require CUDA. CUDA model-env test skipped; no NemoChonk/CUDA validation. | **Provider scope validated at fixture/contract level; not required for N3 CPU; limitations explicit.** |

**No confirmed provider/upstream contract mismatch affecting RAMforge bounded CPU path was found at source/API level.** The remaining gap is **consumer-side integration verification**, not a published provider API break.

---

## 3. Separately scoped RAMforge integration change required for adoption/M1 closure

RAMforge has **not** adopted the candidate and remains pinned to `55166f9` / native `v0.5.0` + 13/29. A separate, explicitly authorized RAMforge pin-adoption/integration change would be required before M1 can close and before M2–M4 target validation can be attempted on the new baseline. Merely bumping the pin is insufficient. The scoped integration work (not performed here) would include:

1. Update `Cargo.toml`/`Cargo.lock` `forge-core` pin to the accepted forgeCORE revision and update `EXPECTED_FORGECORE_REV` in `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`.
2. Align RAMforge native verifier/manifest/docs/toolchain references to target `b13531` `517de4be6` + **14 patches / 30 files** (currently `v0.5.0` + 13/29) and perform a clean native CPU rebuild/relink; current `scripts/test.sh` comments/docs reference v0.5.0 and must be updated with the authorized change.
3. Run RAMforge workspace `cargo check`, clippy, full tests and targeted bounded-CPU/residency/adapter suites against the rebuilt target native libraries (including `forgecore_dependency_contract` and `scripts/verify-native-r124.sh` or successor target-aware verifier; old verifier expects old manifest/hashes).
4. Verify bounded CPU provider behavior against target (live host/file-backed tensor storage, `MmapNoPrefetch`/no-repack, effective readback/M5 policy path, explicit token decode/logits, cleanup) on available fixtures; record exact evidence and limitations.
5. Then separately authorize/implement M2–M4 target-specific validation: NemoChonk target load/residency/effective-config/memory/cleanup measurements (M2), authoritative hybrid-state bytes (M3), native `tekken-num3` validation/tokenizer decision (M4), then M6/N3 authorization.

This is characterized for future scoping only; no runtime/provider-pin/native change was made in this watch review.

---

## 4. Consumer acceptance and M1–M4 status

**Consumer acceptance result:**

- **Accepted at provider/native baseline and source-contract level:** N2.2 migration, manifest/hash traceability, raw ABI/forge-sys updates, clean CPU/CUDA builds, provider fixture/contract regression evidence, public `forge-core` API/contract preservation, and documented limitations.
- **Not accepted / not available:** target-model validation (no NemoChonk load/context/tokenizer/inference), RAMforge consumer integration build/test against target, live target bounded-CPU residency/memory/cleanup measurements, authoritative hybrid-state bytes, tokenizer validation/parity, manual validation.
- **Specific provider/upstream dependencies remaining:** none found for provider migration baseline itself; target-model/tokenizer/state validation remains separate target work (M2–M4/N3-scope, not authorized). Hardware model-env Qwen2.5 test skipped; target-only features beyond committed fixtures untested.
- **RAMforge needs a separately scoped integration change:** **Yes** — pin/dependency/manifest/verifier/native rebuild/relink and consumer workspace tests, described in §3; not authorized/performed now.
- **Can M2–M4 legitimately advance?** **No, not yet.** M1 remains open pending consumer integration verification; M2 requires target NemoChonk bounded-CPU load/residency/memory/cleanup validation; M3 requires authoritative state-byte measurement; M4 requires target tokenizer validation. N3 remains NO-GO.

| Outcome | Updated status | Remaining dependency / owner |
|---|---|---|
| **M1** Native NemoChonk compatibility | **In Progress/open** — provider N2.2 evidence accepted at provider baseline/source-contract level; consumer integration verification pending | Separately authorized RAMforge pin-adoption/rebuild/relink/workspace tests + target baseline acceptance; provider/upstream no blocking migration dependency found |
| **M2** Bounded CPU runtime guarantees | **Blocked** (unchanged) | Requires M1 closure + separately authorized target NemoChonk bounded-CPU load/all-tensor host+file-backed/effective-config/memory-breakdown/cleanup evidence; RAMforge N2-R/M5 synthetic side ready (1,314/0/138) |
| **M3** Authoritative hybrid-state resource facts | **Blocked** (unchanged) | Requires target baseline/context measurement; no authoritative bytes yet; `state_size` serialization-only; `RequiredResourcesUnknown` fail-closed correct |
| **M4** Tokenizer compatibility | **Blocked** (unchanged) | Requires target build/load + `tekken-num3` validation; source presence only; explicit-token smoke boundary without parity claim |
| **M5** RAMforge bounded CPU safety | **Complete** (predecessor) | No change; synthetic/pure tests only; does not authorize N3 |
| **M6/N3** | **NO-GO / not authorized / not started** | Separate future authorization after M1–M4 evidence |

---

## 5. Required next handoff

- **forgeCORE provider:** N2.2 evidence is sufficient for RAMforge consumer review; no additional provider change requested at this time. Provider should remain available for questions if RAMforge's authorized target rebuild/adoption uncovers a revision-specific issue; retain issue #12/evidence as authority. No provider issue created.
- **RAMforge decision:** separately authorize/scope pin adoption/integration change (§3) and then M2–M4 target validation; until then keep pin `55166f9`, N3 NO-GO. No speculative runtime changes made now.
- **M2–M4 owners:** remain Blocked on M1 closure/consumer adoption and target-specific evidence; no model/tokenizer execution authorized.

---

## 6. Coordination, Git and Hub state

- **RAMforge issue #27** (`https://github.com/NeonMC23/RAMforge/issues/27`, Project item `PVTI_lAHOBCifs84BwXpczhT8PCo`) records this consumer reassessment (tracking snapshot closed/Done after publication; final comment/readback in Hub).
- **Shared Hub phase:** `M1-M4-NEMOCHONK-NATIVE-READINESS` open; shared phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` Blocked; M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` Blocked; M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` Blocked; phase/M1 bodies updated with N2.2 consumer review.
- **Provider authority:** forgeCORE N2.2 issue #12 closed/Done `2026-12-22T15:27:34Z` (item `PVTI_lAHOBCifs84BwXpczhT57vg` Done); provider delivery comments on RAMforge #26/#23 recorded; no provider/native/RAMforge runtime edits by this review.
- **Docs updates:** new reassessment report, M1 follow-up report addendum, M1–M4 readiness report addendum, docs README, roadmap.
- **Git state:** starting public `main` `d2a1a702c7eb762f2cd4d49e00c3b895cc3ec9ab`; docs commit containing this report and closeout readback recorded in RAMforge issue #27/Hub; branch `main`, local/origin/public match, clean worktree; code and provider pin unchanged. **Manual validation: NOT TESTED.**

---

## 7. b13531 candidate consumer validation addendum (2026-12-22)

The separately scoped consumer validation was performed in isolation and is recorded in [`../M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md`](../M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md) (RAMforge issue #28 / item `PVTI_lAHOBCifs84BwXpczhT8vxw`). Fresh isolated target `517de4be6`/`b13531` + manifest `1abc783...` 14 patches/30 files verified; independent clean CPU and CUDA target builds succeeded; RAMforge pin-only compile succeeds (pre-migration tests 1,313/1/138, sole failure `EXPECTED_FORGECORE_REV`); bounded 7-file metadata/verifier/test-helper migration yields **1,314 passed / 0 failed / 138 ignored** CPU and CUDA-linked, migrated verifier passes CPU and full independent CUDA. Compatibility: source/API **Compatible**; compile **Compatible**; non-model workspace tests **Requires Migration** (metadata/verifier only, no behavioral regressions); hardware/real-model/NemoChonk/tokenizer/state **Untested/Inconclusive**. Recommendation **GO WITH PREREQUISITES** for a separately authorized production pin-adoption change; production pin `55166f9`/native `v0.5.0`+13/29 remains unchanged in this review; **M1 remains In Progress/open** until explicit adoption; **M2–M4 Blocked**, **M5 complete**, **N3 NO-GO**; no provider handoff needed; **manual validation NOT TESTED**.

---

## 8. N2.3 provider successor consumer review addendum (2026-12-22)

N2.3 is now the current review target and N2.2 (`38ee3ed`) is historical: [`../M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md`](../M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md) (RAMforge issue #29 / item `PVTI_lAHOBCifs84BwXpczhUEXiw`). N2.3 public `8fe14e3` / implementation `9d11a9e` (target `517de4be6`/`b13531`; manifest `65a4b14b...`; 14 patches/30 files) fixes the N2.2-adapted native paged multi-stream splitter abort (FC-N23-01, patch 0006) and internal `deepseek41`/`hy_v4_flash` bounds (FC-N23-02/03) with no public API/ABI/contract change. The N2.2 seven-file migration remains structurally valid but requires N2.3 revision/hash/CUDA-digest adjustments (`llama-kv-cache.cpp` hash `19d87fce...`; N2.2-migrated verifier fails on N2.3 source hash). Isolated N2.3 validation: manifest apply/replay/verify exit 0, independent clean CPU/CUDA builds, migrated verifier pass, full non-model workspace **1,314 passed / 0 failed / 138 ignored** CPU and CUDA-linked; source/API **Compatible**, non-model tests **Requires Migration**, hardware/real-model/NemoChonk/tokenizer/state **Untested/Inconclusive**. Recommendation **GO WITH PREREQUISITES** for separately authorized production adoption; production pin remains `55166f9`/native `v0.5.0`+13/29; **M1 remains In Progress/open**, **M2–M4 Blocked**, **M5 complete**, **N3 NO-GO**; no provider handoff required; **manual validation NOT TESTED**.
