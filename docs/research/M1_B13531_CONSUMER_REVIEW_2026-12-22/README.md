# M1 — b13531 candidate consumer validation review (2026-12-22)

**Mission:** Complete the RAMforge-side consumer review of forgeCORE N2.2 candidate `38ee3ed907a5759ebffd2df887df0c39eaf4b315` / native target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) in an isolated environment, determine exact required RAMforge changes, and issue an evidence-backed adoption recommendation.
**Recommendation:** **GO WITH PREREQUISITES** for a separately authorized RAMforge production pin-adoption change. The candidate is consumer-compatible after a small, bounded metadata/verifier migration; no runtime logic or public API changes are required. This review does not authorize or perform adoption.
**Status:** Isolated consumer validation complete; production RAMforge pin unchanged at forgeCORE `55166f98327187c45be245c7b734e90555ab2192` / native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files. **M1 remains In Progress/open** pending explicit production pin adoption; **M2–M4 remain Blocked**; **M5 complete**; **N3 remains NO-GO, not started, not authorized**.
**Starting RAMforge baseline:** public `main` `996b7928a39d6f878b83f606fe9b8c7aafaa1a84` (clean; local/origin/public match at review start).
**Candidate:** forgeCORE public `main` `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`); upstream target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`); manifest SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`; **14 patches / 30 changed files**; provider N2.2 issue #12 closed/Done `2026-12-22T15:27:34Z`.
**RAMforge tracking record:** issue #28 (`https://github.com/NeonMC23/RAMforge/issues/28`), Project item `PVTI_lAHOBCifs84BwXpczhT8vxw`; shared Hub phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` Blocked; M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` Blocked; M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` Blocked.
**Manual validation:** **NOT TESTED**.

**Scope and boundaries:** RAMforge-only consumer review and isolated validation under `/var/tmp/m1-consumer-review`. No production RAMforge runtime, pin, lockfile, script, verifier or documentation pin statement was changed by this review; no forgeCORE/upstream/llama.cpp/ggml/forge-sys edit; no NemoChonk or real-model artifact access/load, context creation, tokenizer execution, inference, or hardware model validation. Model-dependent tests remain ignored/unexecuted. No N3 authorization or M1 closure is claimed.

---

## 1. Observed baseline and candidate state

| Item | Observed value |
|---|---|
| RAMforge production `main` | `996b7928a39d6f878b83f606fe9b8c7aafaa1a84`; clean; local/origin/public match at review start |
| RAMforge production pin / native | forgeCORE `55166f98327187c45be245c7b734e90555ab2192`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files |
| Candidate forgeCORE public `main` | `38ee3ed907a5759ebffd2df887df0c39eaf4b315`; isolated clone clean; implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19` |
| Candidate native target | `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`); isolated `native/src` exact target |
| Candidate manifest | `patches/native-manifest.json` SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`; schema 1; 14 patches / 30 applied files |
| Provider evidence baseline | forgeCORE N2.2 evidence accepted in prior reassessment (`docs/research/M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md`): provider CPU workspace 544/0/78, CUDA fixture/contract hardware 44/44 (Qwen2.5 model-env skipped), forge-sys layout 13/13, public `forge-core` API/contracts unchanged, no NemoChonk/real-model/target-model/manual validation |
| Isolated environment | `/var/tmp/m1-consumer-review/{forgeCORE,native,RAMforge,logs}`; not part of production Git repositories |

No provider correction or clarification was identified during this consumer review. No forgeCORE issue, comment, or handoff was created.

---

## 2. Isolated consumer validation performed

### 2.1 Candidate native source and manifest

A fresh isolated `native/src` clone of upstream target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) was prepared from the local upstream clone, and the candidate forgeCORE manifest/series was applied cleanly:

| Check | Result |
|---|---|
| `python3 scripts/native_patches.py hash-check` | exit 0 — 14 patch hashes verified |
| `python3 scripts/native_patches.py verify-applied .../native/src` | exit 0 — all 30 patched files match manifest hashes |
| `python3 scripts/native_patches.py verify-series .../native/src` | exit 0 — 14 patches apply cleanly to `b13531` `517de4be6...` and reproduce 30 changed files |
| `FORGE_LLAMA_DIR=.../native sh scripts/verify-native-pin.sh` | exit 0 — native pin verified as `b13531 517de4be6...`; patch series matches manifest |
| `git -C .../native/src status --porcelain=v1` | 30 changed files; 0 untracked; HEAD `517de4be6...` |

Critical applied-source hashes confirmed against the candidate manifest:

| File | SHA-256 |
|---|---|
| `ggml/include/ggml-cuda.h` | `1b6ba110a89def673e2f7053d5828e012ee544e49048116b079debb725392301` |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `88fe865678fecc3aa5e7707b4d4e862c33c62cd8917a289cb8c02b6f49c40af2` |
| `include/llama.h` | `5b72a91c382b93ebc655abe642415517add79385fdd74e9dd8f8c30617fcc714` |
| `src/llama-context.cpp` | `5ee7f9c77edeed3d2d7c76e7b8be5ecb61f7917cc599a93134747b6d3c98589e` |
| `src/llama-kv-cache.cpp` | `388fb53cdee88bf1a3d4823e61aa8a129a03698d7caee648e47c5709b7cb6d13` |

### 2.2 Independent native builds

Both native builds were clean, independent RAMforge-review rebuilds in the isolated native root using the cached CMake/CUDA toolchain (`cmake` from `.../root/usr/bin`, `LD_LIBRARY_PATH` including `.../root/usr/lib`):

| Build | Configuration | Result / artifacts |
|---|---|---|
| CPU | `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, tests/examples/tools/server/app off; CMake configure and `--build -j4` | **exit 0**; `build/bin/libllama.so.1.2.0`, `libggml.so.1.3.0`, `libggml-cpu.so.1.3.0`, `libggml-base.so.1.3.0` present; CPU `libllama.so.1.2.0` SHA-256 `fe42bb8f72e610a5366020e64568529c15278c3d61af822d98cc71b26b85bacc` |
| CUDA | `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`, `CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA toolkit root `.../opt/cuda` (13.5.37), tests/examples/tools/server/app off; CMake configure and `--build -j4` | **exit 0**; `build-cuda/bin/libllama.so.1.2.0`, `libggml.so.1.3.0`, `libggml-cpu.so.1.3.0`, `libggml-base.so.1.3.0`, `libggml-cuda.so.1.3.0` present; `libggml-cuda.so.1.3.0` SHA-256 `21f8dd96d13df908b97584afedca78ff21ac3ccd0241135511d15fe2966f6424`; required R12.2–R12.4 procedure symbols **7/7 present** by `nm -D` |

The provider's candidate CUDA build at `/var/tmp/forge-n22/native/build-cuda/bin` is a separate artifact (`libggml-cuda.so.1.3.0` SHA-256 `89d5f70df39aa2abe5a7cdb3e13aaf795f49c21524fee6dac6894983fa517d6e`). Its required R12.2–R12.4 procedure symbols are present (7/7), and it was used for the provider-CUDA-linked consumer test run in §2.4. It is not treated as an independently rebuilt artifact. The independent review rebuild produced a different digest (`21f8dd96...`) for the same candidate source and configured toolchain/flags, confirming that CUDA artifact hashes are build-environment/path dependent; the canonical adoption build's actual digest must be recorded, and `--expected-sha256` may validate an independently rebuilt artifact.

### 2.3 RAMforge isolated compile and pre-migration tests

The isolated RAMforge clone at production base `996b792` had only `Cargo.toml` and `Cargo.lock` changed to pin forgeCORE `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (3 lockfile source entries updated), with no production edit:

| Command (isolated clone, candidate native env) | Result |
|---|---|
| `cargo fetch --locked` | completed (candidate Git revision fetched) |
| `cargo check --workspace --all-targets --locked` | **exit 0** (only pre-existing warnings: unused `mut`, optional `serde`/`serde_json` dependency warnings) |
| `cargo test --workspace --locked --lib --tests --no-fail-fast` before migration edits | 44 test targets; **1,313 passed / 1 failed / 138 ignored**; sole failure `workspace_pins_full_forgecore_git_revision_without_local_patch` at `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs:54` — expected hardcoded `EXPECTED_FORGECORE_REV` (`55166f98...`) mismatch. No behavioral/API test failure. |
| `scripts/verify-native-r124.sh --root .../native --skip-cuda` before migration edits | **exit 1** — `verify-native-r124: upstream pin mismatch: got 517de4be6..., expected 7fe450e...` |

### 2.4 Minimal bounded migration exercised in isolation

Only the following isolated-clone edits were applied to discover hidden failures and validate the migration surface; they are **not** applied to production:

| File | Isolated migration change |
|---|---|
| `Cargo.toml` | `forge-core` workspace Git `rev` → `38ee3ed907a5759ebffd2df887df0c39eaf4b315` |
| `Cargo.lock` | Three forgeCORE source entries (`forge-core`, `forge-staging`, `forge-sys`) → same candidate revision |
| `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs` | `EXPECTED_FORGECORE_REV` → `38ee3ed907a5759ebffd2df887df0c39eaf4b315` |
| `crates/ramforge-runtime/src/gpu_runtime.rs` | Comment to 14-patch/`b13531`; `R12_4_NATIVE_UPSTREAM_PIN` → `517de4be6...`; `R12_4_FORGECORE_REV` → `38ee3ed...`; `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256` → independent review candidate CUDA artifact hash `21f8dd96d13df908b97584afedca78ff21ac3ccd0241135511d15fe2966f6424` (canonical adoption build records its actual digest) |
| `crates/ramforge-runtime/src/runtime_intel/residency.rs` | `CapabilityMatrix::pinned().native_pin` → `517de4be6d22b2a9d6612a384d8d4520ba519cd5` |
| `scripts/verify-native-r124.sh` | Target pin/comments, 14 patches / 30 changed files, patch 0014 SHA-256 `7e4f4480...`, five critical applied hashes from §2.1, CPU SONAMEs `.so.1.2.0`/`.so.1.3.0`, CUDA library `.so.1.3.0`, new reference CUDA hash, target-aware messages; filename retained for evidence scripts |
| `scripts/test.sh` | Update stale `v0.5.0` message to `b13531` / 14-patch series; honor `FORGE_LLAMA_BUILD_DIR` (default `build`) for library resolution and export it so `scripts/test.sh` also works with `build-cuda` like `forge-sys` |

Results after the isolated migration:

| Check | Result |
|---|---|
| `sh scripts/verify-native-r124.sh --root .../native --skip-cuda` | **exit 0**; target pin `517de4be6...`, 30 changed files / 14-patch series, five source hashes and CPU libraries verified |
| `sh scripts/test.sh --workspace --locked --lib --tests` (isolated CPU candidate) | **exit 0**; 44 targets; **1,314 passed / 0 failed / 138 ignored** |
| Full workspace suite linked against provider candidate CUDA build (`FORGE_LLAMA_BUILD_DIR=build-cuda`) | **exit 0**; 44 targets; **1,314 passed / 0 failed / 138 ignored**; no undefined-symbol or shared-library load error |
| Full workspace suite linked against independently built candidate CUDA artifacts (`FORGE_LLAMA_BUILD_DIR=build-cuda`, clean target dir, via migrated `scripts/test.sh`) | **exit 0**; 44 targets; **1,314 passed / 0 failed / 138 ignored**; no undefined-symbol or shared-library load error |
| `sh scripts/verify-native-r124.sh --root .../native` (full CPU + CUDA/source/symbol verification, independently built artifact) | **exit 0**; pin `517de4be6...`, 30 changed files / 14-patch series, five source hashes, CPU libraries, CUDA artifact SHA-256 `21f8dd96...` and 7 required procedure symbols verified |
| `cargo clippy --workspace --all-targets --locked` (without `-D warnings`) | **exit 0** with pre-existing warnings only; strict `-D warnings` exit 1 on 114 pre-existing RAMforge lints in untouched files (e.g. `intelligence/predict.rs`, `memory_intel/pressure.rs`, `onboarding/model.rs`, `runtime_intel/controller.rs`), not a candidate regression |
| `cargo check --workspace --all-targets --locked` after migration | **exit 0** (pre-existing warnings only) |

The 138 ignored tests were left unexecuted because they require cgroup delegation, manual benchmarks, or explicit real/model fixture environment variables (`FORGE_TEST_MODEL`, `FORGE_DRAFT_MODEL`, `FORGE_TINY_QWEN2MOE`, `FORGE_PAGED_KV_MODEL`, `FORGE_M33_*`, `FORGE_GPTNEOX_MODEL`, `FORGE_DEEPSEEK_MODEL`, `FORGE_REAL_MOE_DEEPSEEK_GGUF`) covering real adapter, paged-KV, MoE, inference, tokenizer, speculative, CLI enforcement and resource-profile paths. No model was loaded, no tokenizer was executed, and no inference was run. The `scripts/test.sh` migration keeps the existing fixture auto-detection behavior but the isolated native root has no model fixture; explicit model envs were unset for all runs.

---

## 3. Compatibility classification matrix

| Area | Classification | Evidence / boundary |
|---|---|---|
| **Static / source API compatibility** | **Compatible** | Independent public-source comparison in prior reassessment found public `forge-core` API/contracts preserved; compiler check against candidate `38ee3ed` with no runtime source edits succeeds. `ramforge-runtime` consumes safe `forge-core`; no direct `forge-sys`/FFI dependency. |
| **Workspace compilation / linking** | **Compatible** | `cargo check --workspace --all-targets --locked` exit 0; isolated workspace tests build and link against independent CPU and provider CUDA candidate artifacts; `forge-sys` build-script/header/ABI probes pass during compilation. Raw `forge-sys` internal layout changes (`llama_context_params` 184, `ggml_backend_dev_caps` 6) are encapsulated by forgeCORE and require clean rebuild/relink, not RAMforge API migration. |
| **Existing non-model workspace tests** | **Requires Migration** | Before migration: 1,313 passed / 1 failed / 138 ignored; sole failure is hardcoded `EXPECTED_FORGECORE_REV`. After bounded metadata/constant migration: 1,314 passed / 0 failed / 138 ignored on CPU and CUDA-linked builds. No runtime behavioral test failures found. |
| **Native verifier / toolchain metadata** | **Requires Migration** | Old `scripts/verify-native-r124.sh` rejects target as expected (old pin/13 patches/29 files/old SONAMEs/reference hash); migrated verifier passes CPU and independent-CUDA checks. `gpu_runtime.rs`, `residency.rs`, `scripts/test.sh`, README/docs current pin statements need aligned updates. |
| **Provider fixture/contract hardware validation** | **Compatible (provider evidence accepted; not repeated as model validation)** | Provider N2.2 reported RTX 3050 fixture/contract 44/44, CPU 544/0/78, layout 13/13, clean CPU/CUDA builds; provider evidence reviewed and accepted at provider baseline/source-contract level. No NemoChonk/real-model artifact validation. |
| **RAMforge hardware/CUDA model paths** | **Untested** | CUDA-linked non-model workspace tests pass, but all RAMforge CUDA/model tests are `#[ignore]` and require real/fixture GGUF env; none were executed. No claim of live CUDA paged-KV/MoE inference on target. |
| **Real-model / NemoChonk / tokenizer / state validation** | **Untested / Inconclusive** | No NemoChonk or real-model artifact access/load, context creation, effective-config readback, memory/state measurement, tokenizer execution or inference. M2–M4 remain Blocked; N3 NO-GO. |
| **Unsupported** | **None confirmed for reviewed consumer surface** | No confirmed public API mismatch or unsupported consumer feature at compilation/contract level. Target NemoChonk execution remains unvalidated/unsupported for N3 until separately authorized evidence exists. |

---

## 4. Exact RAMforge changes required for production adoption

The isolated validation confirms the production adoption change is bounded to metadata, dependency pin, verifier, test helper and current-reference docs; **no RAMforge runtime logic/API change was required to pass the full non-model workspace suite**. Candidate adoption would change these files in one coherent commit:

1. **`Cargo.toml`**: workspace `forge-core` `rev` → `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (full 40-character SHA; no `[patch]`).
2. **`Cargo.lock`**: regenerate/update three forgeCORE package source entries (`forge-core`, `forge-staging`, `forge-sys`) to the same revision; review no unrelated lock changes.
3. **`crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`**: `EXPECTED_FORGECORE_REV` → `38ee3ed907a5759ebffd2df887df0c39eaf4b315`.
4. **`crates/ramforge-runtime/src/gpu_runtime.rs`**:
   - comment: pinned 14-patch native build (`b13531` + forgeCORE native series);
   - `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256` → actual canonical clean candidate CUDA artifact hash recorded in adoption evidence (independent review build observed `21f8dd96d13df908b97584afedca78ff21ac3ccd0241135511d15fe2966f6424`; provider candidate artifact observed `89d5f70df39aa2abe5a7cdb3e13aaf795f49c21524fee6dac6894983fa517d6e`);
   - `R12_4_NATIVE_UPSTREAM_PIN` → `517de4be6d22b2a9d6612a384d8d4520ba519cd5`;
   - `R12_4_FORGECORE_REV` → `38ee3ed907a5759ebffd2df887df0c39eaf4b315`.
5. **`crates/ramforge-runtime/src/runtime_intel/residency.rs`**: `CapabilityMatrix::pinned().native_pin` → `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (recommend referencing `R12_4_NATIVE_UPSTREAM_PIN` in a follow-up only if desired; current metadata constant update is sufficient).
6. **`scripts/verify-native-r124.sh`**:
   - header/comments: forgeCORE revision `38ee3ed...`, 14-patch / 30-file series, upstream pin `b13531` `517de4be6...`, patch 0014 (`7e4f4480c9465281f1cf645373ca163df771eb4d7dc0af2c5a935dd24f8ef86f`) paged-KV CUDA metadata stream ordering;
   - `EXPECTED_PIN` → `517de4be6...`; `EXPECTED_CHANGED_FILES` → `30`; patch 0014 checksum/message updates;
   - critical source hashes → the five candidate hashes in §2.1;
   - CPU libraries → `libllama.so.1.2.0`, `libggml.so.1.3.0`, `libggml-base.so.1.3.0`, `libggml-cpu.so.1.3.0`; CUDA library → `build-cuda/bin/libggml-cuda.so.1.3.0`;
   - reference CUDA hash → canonical adoption artifact hash and 14-patch final message. Keep script filename for compatibility.
7. **`scripts/test.sh`**: update stale `v0.5.0` error guidance to `b13531` / 14-patch series; honor/export `FORGE_LLAMA_BUILD_DIR` (default `build`) and resolve `FORGE_LLAMA_DIR`/`lib_dir` consistently for CPU (`build`) and CUDA (`build-cuda`) runs.
8. **Current-reference documentation pin statements** (on adoption, not in this isolated review): update active pin/native-series/SONAME/reference-hash statements in `README.md` (ecosystem role, adapter pin, Build & Test), `docs/FORGECORE_INTEGRATION.md` (status, dependency declaration, contract notes, §4 native prerequisite, upgrade procedure/limits as applicable), `docs/README.md` (current pin/native substrate lines), `docs/roadmap/DEVELOPMENT_ROADMAP.md` (header current pin/native lines and active current-pin notes), and refresh or explicitly date-mark `docs/handoff/GPU_ENVIRONMENT.md` if treated as current environment reference. Historical research/handoff evidence records retain their historical pins and must not be rewritten as if they used the candidate.

No changes are required in RAMforge runtime public types, adapter logic, feature flags, crate versions, or API surface. The candidate's raw `forge-sys` ABI changes remain forgeCORE-owned and require clean native/Cargo rebuild/relink.

---

## 5. Rebuild, relink, deployment implications and risks

- **Clean native rebuild/relink required:** the candidate target changes upstream base (`v0.5.0` → `b13531`), native patch series (13/29 → 14/30), library SONAMEs (`0.25.1` → `1.3.0`/`1.2.0`) and internal raw ABI (`llama_context_params` 168→184, `ggml_backend_dev_caps` 5→6). Production adoption must build clean CPU (`build`) and CUDA (`build-cuda`) native trees from target `517de4be...` + candidate manifest; do not mix old and new `build*` directories, libraries or object files. Rebuild Cargo targets for the adopted pin (prefer a clean target or at least force `forge-sys` rebuild/relink) so link probes/FFI layout reflect the new headers and libraries.
- **Loader and build-dir semantics:** `forge-sys` reads `FORGE_LLAMA_DIR` and `FORGE_LLAMA_BUILD_DIR` (default `build`), expecting libraries under `$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin` and headers under `$FORGE_LLAMA_DIR/src/{include,ggml/include}`. The migrated `scripts/test.sh` honors `FORGE_LLAMA_BUILD_DIR`; run with matching `LD_LIBRARY_PATH` (plus CUDA runtime libs for CUDA). `verify-native-r124.sh` validates `build` and `build-cuda` under the chosen root.
- **Artifact provenance / reproducibility:** verify source state via candidate forgeCORE `hash-check`/`verify-applied`/`verify-series`/`verify-native-pin.sh` and RAMforge migrated verifier; record actual CPU/CUDA artifact SHA-256 values and toolchain/path. CUDA artifact hashes are build-environment dependent; use `--expected-sha256` for independent rebuilds exactly as documented.
- **Deployment coupling:** RAMforge binaries and native shared libraries must be deployed together; consumers must not load old `0.25.1` libraries against the new forgeCORE pin or new `1.3.0` libraries against the old pin. The public Rust API remains compatible, so application source migration is limited to dependency pin/lock and metadata/doc updates; rollout still requires relink/redeploy verification.
- **Verification limits:** strict Clippy `-D warnings` failure is pre-existing in RAMforge and unrelated to this candidate; plain Clippy exits 0. Provider CUDA/fixture tests and this review's CUDA-linked workspace tests do not establish target NemoChonk or real-model execution, tokenizer behavior, memory/state facts or N3 readiness. Model-dependent ignored tests require separate authorization and environment.
- **Stale-artifact risk:** old hardcoded pin constants and verifier hashes fail fast (as observed), but `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256` and `CapabilityMatrix::pinned().native_pin` are metadata that would silently misreport the baseline if not updated. `R12_4_FORGECORE_REV` is emitted in benchmark reports, so stale values would misattribute future evidence. Update them in the same adoption commit.

---

## 6. Recommendation and prerequisites

**Recommendation: GO WITH PREREQUISITES** for a separately authorized RAMforge production pin-adoption change from `55166f9` / `v0.5.0`+13/29 to `38ee3ed` / `b13531`+14/30.

Rationale: the candidate compiles and links cleanly against independently rebuilt target native artifacts; the existing non-model workspace suite passes 1,314/0/138 after a small, bounded metadata/verifier migration; no public API or behavioral adapter regression was found. It is not an unconditional GO because production adoption is not authorized here and requires the migration, clean rebuild/relink, artifact-hash recording and verification below.

**Prerequisites before adoption/M1 closure:**
1. **Explicit production adoption authorization** separate from this review; until then production remains on `55166f9` / `v0.5.0`+13/29.
2. Apply the bounded §4 change set in RAMforge (pin/lock, constants, verifier, test helper, current-reference docs) as one coherent change; keep production native/current docs consistent.
3. Build clean candidate-native CPU and CUDA trees from `517de4be6...` + manifest `1abc783...`; verify manifest/replay hashes; record actual artifact hashes and CUDA symbol verification; update the reference CUDA hash constant/verifier to the canonical adoption artifact hash.
4. Rebuild/relink RAMforge cleanly against the adopted native trees; run `cargo fetch --locked`, `cargo check --workspace --all-targets --locked`, full workspace tests via migrated `scripts/test.sh` (expected 1,314/0/138 non-model baseline), plain Clippy, and migrated `verify-native-r124.sh` (CPU and full CUDA); retain explicit boundary that strict Clippy pre-existing lints and model-dependent ignored tests are not passing claims.
5. After adoption evidence is published, update M1/Hub; do **not** infer M2–M4/N3 readiness. Target NemoChonk load/residency/memory/cleanup (M2), authoritative hybrid-state facts (M3), `tekken-num3` validation/tokenizer decision (M4) and any N3 attempt require separate explicit authorization.

**Decision/ownership summary:** candidate is **Compatible** at source/API and **Requires Migration** only at consumer metadata/verifier level; real-model/NemoChonk/tokenizer/state/hardware-model validation remains **Untested/Inconclusive**. M1 remains **In Progress/open** pending actual adoption; M2–M4 **Blocked**; M5 **Complete**; M6/N3 **NO-GO / not authorized**. No provider handoff needed.

---

## 7. Coordination, Git and evidence state

- **RAMforge tracking issue #28** (`https://github.com/NeonMC23/RAMforge/issues/28`, Project item `PVTI_lAHOBCifs84BwXpczhT8vxw`) records this review and closeout readback; issue is closed/Done for the review scope after publication, while shared M1 remains In Progress/open pending separate production adoption.
- **Shared Hub phase:** `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` Blocked; M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` Blocked; M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` Blocked; phase/M1 bodies updated with this isolated consumer validation result and next authorization.
- **Provider authority:** forgeCORE N2.2 issue #12 closed/Done `2026-12-22T15:27:34Z` (`PVTI_lAHOBCifs84BwXpczhT57vg` Done); no provider issue/comment created by this review and no provider clarification/correction requested.
- **Isolated environment:** `/var/tmp/m1-consumer-review/forgeCORE` @ `38ee3ed...` clean; `/var/tmp/m1-consumer-review/native/src` @ `517de4be6...` with 30 manifest-patched files; `/var/tmp/m1-consumer-review/RAMforge` isolated clone with 7 uncommitted migration-test files; logs under `/var/tmp/m1-consumer-review/logs/`.
- **Production Git state:** branch `main`, base `996b7928a39d6f878b83f606fe9b8c7aafaa1a84`; this review adds docs only (new report + docs index/roadmap/addenda), no runtime/pin/native change; docs commit containing this report and Hub readback recorded in RAMforge issue #28 and Hub; clean worktree, local/origin/public match after push. **Manual validation: NOT TESTED.**
