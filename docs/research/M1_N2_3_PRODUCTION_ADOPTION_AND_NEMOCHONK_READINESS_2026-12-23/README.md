# M1 — N2.3 production adoption, M1 closure and NemoChonk readiness assessment (2026-12-23)

**Executive decision:** **N2.3 production adoption is complete and M1 production integration is closed.** RAMforge production is now pinned to forgeCORE `8fe14e3df04bad9f980c8dba09a14942056d211e` / native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + N2.3 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` (14 patches / 30 changed files), with clean canonical CPU and CUDA native builds, production verifier success, relinked CPU/CUDA-linked workspace tests passing and synchronized documentation/Hub state.
**NemoChonk readiness:** **~34% demonstrated technical readiness** (point estimate; uncertainty range ~28–40%; medium-low confidence) against the defined bounded-CPU end-to-end goal. This is **not** an execution-success probability. Generic/foundation areas are substantially complete (~87% weighted), while target-specific NemoChonk areas are largely unvalidated (~17% weighted); end-to-end load/inference is **0%** evidenced. **NemoChonk execution: NOT TESTED. Manual validation: NOT TESTED. M2–M4 remain Blocked. N3 remains NO-GO / not authorized.**

**Report scope:** RAMforge production adoption and evidence-backed readiness assessment only. No NemoChonk model loading, context creation, tokenizer execution, inference, CUDA model execution or hardware acceptance testing was performed or authorized. No forgeCORE, llama.cpp, ggml, forge-sys or Studio repository was modified.

---

## 1. Actual before/after production baseline

| Item | Before adoption | After adoption (current) |
|---|---|---|
| RAMforge branch / starting HEAD | `main` @ `cab94c1a7c88679fd2a0fb0b5d6b4e5de313551d` | `main`; implementation commit `857d851601f219910f94d4ecfaaf7d131bf99da2` + references/indexes commit `eb37187f936783956422ea313cd328362216dc86` + report commit containing this file (final HEAD/synchronization in issue #30/Hub) |
| forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` | **`8fe14e3df04bad9f980c8dba09a14942056d211e`** |
| forgeCORE implementation / public state | old NIGHT-CUDA pin | N2.3 implementation `9d11a9ecf10b9112e28b50b476067fc2f183da63`; public HEAD `8fe14e3...`; chain `38ee3ed..9d11a9e..8fe14e3`; issue #13 closed/Done |
| Native upstream | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` | **`b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`** |
| Native patch series | 13 patches / 29 files | **N2.3 14 patches / 30 files** |
| Native manifest SHA-256 | `1abc783c...`/older provider manifest at prior pin | **`65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`** |
| Applied `src/llama-kv-cache.cpp` | `388fb53c...` at N2.2 migration reference | **`19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc`** |
| Canonical native tree | old ignored workspace `native` tree (v0.5.0) | fresh canonical ignored sibling `../native` built from exact N2.3 target + manifest; old v0.5.0 tree preserved outside workspace, not mixed |
| Canonical CUDA reference | old `v0.5.0` reference digest | **`a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`** (from canonical production adoption build) |

The public forgeCORE HEAD was independently rechecked against GitHub: `8fe14e3df04bad9f980c8dba09a14942056d211e` with parent `9d11a9ecf10b9112e28b50b476067fc2f183da63`. The authoritative 40-character revision above was used; no similarly named/stale revision was substituted.

---

## 2. N2.3 identity and manifest verification

- **Target:** llama.cpp/ggml `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (exact tag); N2.3 manifest schema 1, 14 ordered patches / 30 changed files, SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`.
- **Fresh canonical native source:** clean clone at exact target + provider manifest series applied; `hash-check`, apply, `verify-applied`, `verify-series`, `verify-native-pin.sh` all **exit 0**; all 30 applied files match manifest hashes; 30 modified / 0 untracked; applied `src/llama-kv-cache.cpp` SHA-256 `19d87fce...` checked by the production verifier. Old v0.5.0 tree was preserved outside the workspace and never mixed with N2.3 artifacts.
- **Provider changes covered by adoption (from the completed N2.3 review):** patch 0006 paged multi-stream splitter fix (`split_simple` only `n_stream == 1`, target `split_equal` for multi-stream paged contexts; FC-N23-01 abort fixed); patches 0007/0008/0011 blob-index-only updates; internal `deepseek41` DSV4-memory detection and `hy_v4_flash` effective unified-KV caching (FC-N23-02/03); public Rust API/C ABI/contracts/layouts unchanged. No new provider defect or contract ambiguity appeared during production adoption; no forgeCORE handoff was needed/created.
- **Historical preservation:** N2.2/N1/M1 research reports and dated roadmap blocks retain their historical findings/pins; only current-reference docs and the new adoption/readiness report describe the adopted N2.3 baseline.

---

## 3. Production migration and metadata alignment

The bounded migration authorized for production is applied consistently:

| Area | Production state |
|---|---|
| `Cargo.toml` | `forge-core` `rev = "8fe14e3df04bad9f980c8dba09a14942056d211e"`; no path/patch override |
| `Cargo.lock` | forgeCORE package source entries (`forge-core`, `forge-staging`, `forge-sys`) point to `8fe14e3...`; `cargo fetch --locked` exit 0 |
| `EXPECTED_FORGECORE_REV` | `8fe14e3df04bad9f980c8dba09a14942056d211e`; dependency contract test passes |
| `gpu_runtime.rs` | comment updated to 14-patch `b13531`/N2.3; `R12_4_NATIVE_UPSTREAM_PIN` = `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; `R12_4_FORGECORE_REV` = `8fe14e3...`; `R12_4_REFERENCE_CUDA_ARTIFACT_SHA256` = `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a` |
| `runtime_intel/residency.rs` | `CapabilityMatrix::pinned().native_pin` = `517de4be6d22b2a9d6612a384d8d4520ba519cd5` |
| `scripts/verify-native-r124.sh` | target `b13531`, 14/30, patch 0014 hash, N2.3 manifest reference, five N2.3 applied hashes, CPU SONAMEs `.so.1.2.0`/`.so.1.3.0`, CUDA `libggml-cuda.so.1.3.0`, production reference digest `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`, 7 required symbols, target-aware messages |
| `scripts/test.sh` | target-aware `b13531`/14-patch guidance; honors/exports `FORGE_LLAMA_BUILD_DIR` (default `build`; CUDA via `build-cuda`) and resolves matching library directory |
| Current-reference docs | `README.md`, `docs/FORGECORE_INTEGRATION.md`, `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md` updated to adopted pin/native/manifest/workflow; `docs/handoff/GPU_ENVIRONMENT.md` marked historical v0.5.0 snapshot with current pointer; historical research records preserved |

No runtime logic, public API, crate version, dependency shape or architecture classification changed. No production change was needed for the N2.3 paged splitter, DeepSeek41 or HyV4Flash work.

---

## 4. Production CPU/CUDA build and linkage evidence

Both canonical builds used the same fresh `../native/src` tree (exact `517de4be...` + manifest `65a4b14b...`, 30 changed files) and separate clean build directories. No N2.2/old artifacts were reused.

| Build | Exact configuration | Result & artifacts |
|---|---|---|
| CPU (`../native/build`) | `cmake -S ../native/src -B ../native/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CPU=ON -DGGML_CPU_REPACK=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_OPENSSL=ON`; `cmake --build ../native/build -j2` | `**exit 0** (canonical production CPU build)`; ``libllama.so.1.2.0` SHA-256 `fe535140af30a6547a1532b0fc7ccad4102cabb428c6e99ca46c5f02e6f65ad5`; `libggml.so.1.3.0` `cff9125f6088b9eb559273d680ed31277b3a7acbd0e1360c17b83c4bb6fd3f64`; `libggml-cpu.so.1.3.0` `ec766e4f3244b35c261118f58f46d59f2c6206b728c581c04cd3afae119e9170`; `libggml-base.so.1.3.0` `737751dbfafad851fa3ea5e6f0f1108f9c731f75a05fdf18e62e96dddae34db8`` |
| CUDA (`../native/build-cuda`) | `cmake -S ../native/src -B ../native/build-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_CPU=ON -DGGML_CPU_REPACK=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_COMPILER=<cached CUDA 13.5.37 nvcc> -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ -DCUDAToolkit_ROOT=<cached CUDA toolkit> -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_OPENSSL=ON`; `cmake --build ../native/build-cuda -j4` | `**exit 0** (canonical production CUDA build, CUDA 13.5.37, `86-real`)`; ``libggml-cuda.so.1.3.0` SHA-256 `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`; `libllama.so.1.2.0` `06b072f87450b92e74539b57d89a5ab88a37b7c7fb260eff14ae17bacff3edba`; `libggml.so.1.3.0` `009053f6cecbc2406bb01001e0653b1822c990fb66ea3f564a66e000448da356`; `libggml-cpu.so.1.3.0` `d55d1edfa6b5c359456916758069347b00d7dd51f90a74cdc3fff8a40654174c`; `libggml-base.so.1.3.0` `737751dbfafad851fa3ea5e6f0f1108f9c731f75a05fdf18e62e96dddae34db8`` |

**Canonical production CUDA digest:** **`a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`** (used in `gpu_runtime.rs` and `verify-native-r124.sh`; isolated review picks were not copied as production reference). **Required CUDA symbols:** `7/7 required procedure symbols present (`nm -D`)`. **CUDA architecture:** `86-real`; `172 sm_86 ELF entries via `cuobjdump --list-elf``.

**Production verifier:**
- `sh scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR" --skip-cuda` → exit 0 (pin, 30 files, five critical hashes, CPU libs);
- `sh scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` → `**exit 0** (pin, 30 changed files, five critical hashes, CPU libs, CUDA artifact digest `a4f1e49c...`, 7/7 required symbols verified)` (including CUDA digest and 7 required procedure symbols).

**ABI/layout checks:** `cargo check --workspace --all-targets --locked` → exit 0 (pre-existing warnings only); `cargo test -p forge-sys --lib --locked` against the canonical production CPU native build → 13 passed / 0 failed; provider context unit checks → 9 passed / 0 failed (includes the quarantine child fixture check; not target-model execution). `provider pure/ABI checks all exit 0; `forge-sys` 13/13 and context 9/9 (quarantine child fixture check included; not target-model execution)`.

---

## 5. Production regression results and limitations

| Check | Result |
|---|---|
| `cargo fetch --locked` | **exit 0** |
| `cargo check --workspace --all-targets --locked` | **exit 0** (pre-existing warning classes only) |
| Production CPU workspace suite (`FORGE_LLAMA_DIR=<canonical native> FORGE_LLAMA_BUILD_DIR=build scripts/test.sh --workspace --locked --lib --tests`, clean target dir) | **exit 0; 44 targets; 1,314 passed / 0 failed / 138 ignored** |
| Production CUDA-linked workspace suite (`FORGE_LLAMA_BUILD_DIR=build-cuda` via same migrated helper, fresh target dir) | `**exit 0; 44 targets; 1,314 passed / 0 failed / 138 ignored** (fresh target dir; no undefined-symbol or shared-library load errors)` |
| Focused tests: `cuda_paged_kv` 11/0, `kv_intel` 23/0, `runtime_plan` 8/0, `forgecore` 13/0, `runtime_intel` 206/0, `bounded_cpu_foundations` 5/0, `forgecore_dependency_contract` 2/0 | all exit 0; no failures |
| Provider pure/ABI checks against adopted production CPU build (`forge-sys` 13/0; context 9/0) | exit 0 |
| Plain `cargo clippy --workspace --all-targets --locked` | exit 0; pre-existing warning classes only (no `-D warnings` claim) |
| Formatting `cargo fmt --all -- --check` | **exit 1 due pre-existing formatting differences in untouched files** (e.g. `crates/ramforge-cli/src/main.rs`, `crates/ramforge-runtime/src/runtime_intel/residency.rs`); unrelated files were not reformatted. Scoped changed-line check: ``rustfmt --edition 2021 --check` passes on changed `gpu_runtime.rs` and `forgecore_dependency_contract.rs` (exit 0); `residency.rs` pre-existing diffs are in untouched lines; no unrelated reformatting` |
| Documentation/diff checks | ``git diff --check` clean; changed-doc relative links resolve (0 missing, including new report/addenda); no placeholder tokens remain in changed code/docs` |

**Test count explanation:** 1,314 passed / 0 failed / 138 ignored across 44 targets matches the historical non-model workspace baseline; no test was added/removed by this adoption migration. The 138 ignored tests are model/cgroup/manual-gated and were not executed; no model fixture was supplied in the canonical native root. CUDA-linked tests validate compilation/linkage and non-model behavior against the CUDA-enabled native libraries, **not** CUDA model execution or hardware validation. No real-model, NemoChonk, tokenizer-execution, inference, hardware-acceptance or manual validation was performed.

---

## 6. M1 exit-criteria matrix

| Criterion | Status | Evidence / basis |
|---|---|---|
| Exact N2.3 provider revision adopted | **PASS** | forgeCORE public HEAD `8fe14e3...` verified via GitHub; `Cargo.toml`/`Cargo.lock`/`EXPECTED_FORGECORE_REV` all exact revision; implementation `9d11a9e...` |
| Correct patch-series/manifest identity | **PASS** | target `b13531`/`517de4be...`; manifest `65a4b14b...`; 14/30; hash-check/apply/verify-applied/verify-series/verify-native-pin exit 0; 30 files match |
| RAMforge dependency/lockfile consistency | **PASS** | three lockfile source entries match; `cargo fetch --locked` exit 0; dependency contract test 2/0 |
| Native CPU build | **PASS** | clean canonical CPU build exit 0; artifact digests recorded |
| Native CUDA build (environment supported) | **PASS** | clean canonical CUDA build exit 0; CUDA 13.5.37, `86-real`; artifact digest/symbols recorded |
| Production relink and verifier | **PASS** | clean production target dirs; `cargo check` exit 0; full native verifier exit 0; CPU/CUDA-linked suites executed against canonical artifacts |
| Relevant CPU/CUDA regression results | **PASS** | CPU and CUDA-linked **1,314/0/138**; focused/provider-boundary/residency/bounded-CPU tests pass; no failures |
| Runtime/provider contract compatibility | **PASS** | public safe API/C ABI/contracts unchanged in N2.3; no RAMforge runtime changes required; provider build/ABI checks pass |
| Updated documentation and reproducible evidence | **PASS** | current refs/verifier/metadata/docs aligned; adoption report + digests/commands/test evidence published; historical reports preserved |
| Hub state and ownership synchronized | **PASS** | issue #30 closed/Done; existing M1 item marked Done; parent phase remains In Progress; M2–M4 Blocked; N3 NO-GO; Project README/Hub readback verified |

**M1 closure:** **M1 production adoption is complete and closed** (consumer/baseline integration scope). This does **not** make NemoChonk executable or validated: target-model load/residency/state/tokenizer/inference remain unvalidated, M2–M4 remain Blocked, and N3 remains NO-GO/not authorized.

---

## 7. Quantitative NemoChonk readiness calculation

### 7.1 Method and weighting rationale

Goal evaluated: **load NemoChonk through RAMforge, establish a bounded/safe CPU execution configuration, execute a minimal deterministic inference path, and demonstrate reliable cleanup.**

The denominator is a weighted set of ten capability areas totaling **100 weight points**, chosen to reflect importance to that end-to-end path. Target-specific areas carry **76%** of total weight; generic/foundation areas carry **24%**. Scoring rubric per area (0–100%):
- **76–100%:** implemented and **target-model validated/measured** (or fully evidenced production integration for the non-target baseline area);
- **51–75%:** substantial implementation with automated generic/synthetic tests, but target-model application not validated;
- **26–50%:** partial implementation or target source present/compiled, but no target-model validation;
- **1–25%:** source inspection/generic scaffolding only;
- **0%:** no evidence/not executed.

Generic infrastructure does not receive target-specific execution credit. Source presence and successful library compilation do not prove target model load or behavior.

### 7.2 Weighted table

| # | Capability area | Weight | Score | Weighted points | Status / evidence level | Remaining work | Hard blocker? |
|---:|---|---:|---:|---:|---|---|---|
| 1 | Provider baseline and production integration | 10 | 100% | 10.0 | **Production-build-validated:** N2.3 adopted; manifest/source/ABI verified; clean CPU/CUDA builds and workspace tests; public API unchanged | None for baseline; continue regression governance | No (satisfied) |
| 2 | Native architecture recognition and model construction | 10 | 30% | 3.0 | **Source-inspected + production-compiled:** target source contains `nemochonk` architecture dispatch/model code (`src/models/nemochonk.cpp` present); not target-model loaded/validated; RAMforge capability registry does not claim execution | Authorized target model load/construction, architecture/parameter checks on actual GGUF; identify any native load defects | **Yes** |
| 3 | Tensor mapping and graph execution | 10 | 20% | 2.0 | **Source-inspected/compiled + generic metadata support only:** N1 metadata/MXFP4/tensor descriptor handling generic; target tensor mapping/graph/MXFP4 routed execution not exercised | Validate 1,048-tensor target mapping/hybrid graph/MoE/MXFP4 layout and execution | **Yes** |
| 4 | Tokenizer support and tokenization parity | 10 | 20% | 2.0 | **Source-present/unvalidated:** target source includes `tekken-num3` pre-tokenizer/regex/Unicode code; no target tokenizer load/encode/decode/parity; RAMforge explicit-token API tested synthetic only | M4 target `tekken-num3` load/encode/decode/parity and explicit-token-vs-text decision | **Yes (M4/N3 gate; explicit-token-only boundary requires separate decision)** |
| 5 | Hybrid attention/KV/SSM/indexer state semantics | 12 | 10% | 1.2 | **Metadata/source-inspected + fail-closed policy only:** N1 records per-layer KV/SSM/indexer metadata; RAMforge rejects `RequiredResourcesUnknown`; no per-layer authoritative state bytes; provider `state_size` serialization-only, `memory_breakdown` aggregate | M3 measure/derive authoritative hybrid state bytes/bounds after target context access; additive contract only if measurement proves insufficient | **Yes** |
| 6 | Tensor residency and memory accounting | 10 | 25% | 2.5 | **Generic policy tested + fixture-only evidence:** N2-R/M5 generic admission/accounting; tiny-fixture probe 12/12 and 37/37 host+file-backed; target 49.72 GiB artifact, corrected 5.945 GiB active weights vs 15 GiB host/4 GiB VRAM; no target all-tensor/residency memory measurement | M2 load target bounded CPU, verify all tensors host/file-backed (or document exceptions), measure context+compute memory breakdown/headroom | **Yes** |
| 7 | Bounded CPU admission and effective configuration enforcement | 8 | 75% | 6.0 | **Implemented + unit/synthetic tested:** N2-R/M5 X1 bounded policy/admission, file-backed no-prefetch/no-repack contract, effective `n_ctx/n_ctx_seq/n_seq_max/n_batch/n_ubatch` validation/re-admission/typed rejection/cleanup; workspace 1,314/0/138; no live target context | Apply/verify effective config and admission on actual target under M2; add only evidence-driven fixes | No (generic implementation ready; target validation pending) |
| 8 | Finite-logit validation and generation safety | 6 | 80% | 4.8 | **Implemented + unit/synthetic tested:** M5 X2 rejects NaN/+Inf/-Inf before all sampling/generation paths; 11 new tests; workspace pass; no target logits | Validate finite/deterministic target logits under N3/M6 | No (generic guard ready; target validation pending) |
| 9 | End-to-end load, minimal inference and deterministic behavior | 14 | 0% | 0.0 | **Untested / absent:** no NemoChonk artifact load/context/tokenizer execution/inference or deterministic output checks through RAMforge; target model access/execution not authorized | Authorized target load/context/minimal decode, deterministic logit/output checks and evidence | **Yes** |
| 10 | Failure handling, release and zero-residue cleanup | 10 | 25% | 2.5 | **Generic lifecycle/cleanup tested synthetic only:** N2-R/M5 typed rejection/unload cleanup; no target model lifecycle, release/residue measurement | M2/M3 target cleanup/quiescence/zero-residue measurement and failure-path evidence | **Yes** |
| **Total** | | **100** | | **34.0** | | | |

### 7.3 Calculation and interpretation

- **Weighted total:** `(10×100 + 10×30 + 10×20 + 10×20 + 12×10 + 10×25 + 8×75 + 6×80 + 14×0 + 10×25) / 100 = 34.0%`.
- **Generic/foundation subset** (areas 1, 7, 8; weight 24): **20.8 / 24 = ~86.7%**.
- **Target-specific subset** (areas 2–6, 9–10; weight 76): **13.2 / 76 = ~17.4%**.
- **Overall estimate:** **~34%**; uncertainty range **~28–40%**; confidence **medium-low** because weights/scoring are engineering judgment and target-specific evidence is absent, while source/compiled-code credit for areas 2–3 is inherently partial. This percentage measures **demonstrated breadth/depth of technical readiness and validation evidence**, not probability of successful execution. With end-to-end area 9 at 0% and six hard blockers unresolved, actual bounded NemoChonk execution is currently not possible through the authorized validated path.

---

## 8. End-to-end execution gate status

| Gate | Status | Evidence / limitation |
|---|---|---|
| NemoChonk metadata inspection | **READY (metadata-only)** | N0 metadata-only characterization of target artifact and N1 generic metadata/accounting hardening; generic `inspect`/`plan` support metadata; no model payload load |
| Native model load | **BLOCKED / UNTESTED** | Target source contains `nemochonk` model construction code and production libraries compile, but no NemoChonk model load was authorized/performed or validated; RAMforge capability registry does not claim `nemochonk` execution |
| Bounded CPU admission for actual target | **BLOCKED** | Generic bounded CPU admission is ready and fail-closed, but target tensor residency/KV/SSM/indexer state and measured requirement facts are absent; target admission evidence does not exist; unknown state must reject `RequiredResourcesUnknown` |
| Context creation | **BLOCKED / UNTESTED** | No NemoChonk context created or validated; hybrid memory/effective context/readback unmeasured |
| Tokenizer operation | **UNTESTED / BLOCKED** | Target source has `tekken-num3`; no target tokenizer load, encode, decode or parity validation; RAMforge text-prompt/tokenizer path unvalidated; explicit-token path only synthetic |
| Minimal inference | **BLOCKED / UNTESTED** | No NemoChonk decode/logits/inference; N3 not authorized |
| Deterministic output checks | **BLOCKED / UNTESTED** | No target output/logit determinism evidence; generic finite-logit guard is synthetic-tested only |
| Safe cleanup | **BLOCKED / UNTESTED** | Generic cleanup/lifecycle machinery tested; no target load/context/drop/quiescence/zero-residue evidence |
| CUDA or partial GPU execution | **UNSUPPORTED / UNTESTED** | No NemoChonk CUDA/partial-GPU evidence; validated callback dtypes exclude MXFP4; target model not loadable/executed; CUDA model execution and GPU offload validation are outside this authorization |

---

## 9. Remaining blockers and ownership

1. **Target-native NemoChonk model load/construction/tensor mapping/graph execution — hard blocker.** Owner: upstream llama.cpp/ggml + forgeCORE/native; RAMforge consumer validation. Target source/compilation exists in `b13531` (e.g. `src/models/nemochonk.cpp`), but no target artifact load, architecture/metadata validation, tensor-mapping check, MXFP4 routed layout/compute verification or graph execution has been performed. Required evidence: authorized target load attempt, tensor count/type/layout validation, graph/MoE/hybrid execution under a bounded test, and explicit error/failure semantics.
2. **Hybrid attention/KV/SSM/indexer state semantics and authoritative bytes — hard blocker (M3).** Owner: upstream architecture semantics + forgeCORE facts; RAMforge accounting/validation. N1/N2 established metadata and unknown-state handling; `state_size` remains serialization-only and `memory_breakdown` aggregate; no per-layer state bytes/bounds. Required evidence: target measurement/derivation of authoritative state sizes or measured conservative admission bounds; no zeroing unknowns; additive per-layer contract only if separately justified/authorized.
3. **Target tensor residency, memory/effective-configuration measurement and cleanup — hard blocker (M2).** Owner: forgeCORE/native facts + RAMforge validation. Generic bounded CPU policy/M5 is ready, but target 49.72 GiB artifact / 5.945 GiB active-weight arithmetic vs limited host RAM has no live all-tensor host/file-backed, context+compute memory breakdown, effective-config or cleanup evidence. Required evidence: authorized bounded target load/context measurement with host/file-backed tensor counts, effective readback/policy validation, memory/headroom accounting, and zero-residue unload/cleanup (or typed capacity rejection).
4. **`tekken-num3` tokenizer support/parity — hard blocker for text-prompt/general execution and M4 evidence gate.** Owner: upstream llama.cpp/ggml + forgeCORE wrapper/evidence; RAMforge input-policy/text-path decision. Target source inclusion is not validation; no target tokenizer load/encode/decode/round-trip/parity evidence. Required evidence: target tokenizer operation/parity or an explicitly authorized explicit-token-only scope; no tokenizer-parity claim without evidence.
5. **RAMforge-side code:** no additional RAMforge runtime/API change is currently known to be required for the M2 target-load slice; N2-R/M5 bounded CPU, effective-config, finite-logit and cleanup foundations remain implemented/tested. Any future additive RAMforge changes must follow target measurements (e.g. if aggregate memory/state facts cannot bound admission or tokenizer decision requires policy work), not speculation.
6. **Provider handoff:** No provider defect or contract ambiguity was discovered in N2.3 production adoption; no new forgeCORE issue/comment was created. Future target-native M2/M3/M4 evidence requests belong to existing Hub/provider coordination and require separate authorization/artifact access; RAMforge must not modify forgeCORE/upstream.

---

## 10. Recommended next milestone and dependencies (not started)

**M1 now enables:** the production N2.3 baseline (`b13531` + 14/30 manifest) with verified CPU/CUDA builds, verifier, ABI/linkage and consumer regression coverage; generic RAMforge bounded-CPU, effective-config, finite-logit and cleanup policy remain ready. It removes the old provider/native baseline blocker but supplies **no** target-model execution evidence.

**Recommend smallest next phase after M1: `M2-A — NemoChonk bounded-CPU target load, residency, effective-config and cleanup evidence` (separate explicit authorization required; no tokenizer execution, inference or N3).**
- **Entry conditions:** M1 closed (met); explicit authorization for authorized target artifact access/load under the bounded CPU path; read-only artifact handling; bounded CPU policy (CPU-only, file-backed `mmap-no-prefetch`, no CPU repack, one sequence, tiny context/ubatch as policy allows); no GPU/CUDA model execution, tokenizer/text-prompt execution, inference or provider edits; typed capacity rejection is a valid outcome.
- **Scope:** attempt target model load through RAMforge bounded CPU path and adopted N2.3 native baseline; verify metadata/preflight and exact architecture/model construction behavior; verify all target tensors are host/file-backed (or record exact exceptions/fail-closed rejection); validate effective `n_ctx/n_ctx_seq/n_batch/n_ubatch/n_seq_max` readback and M5 effective-config policy; capture measured `Context::memory_breakdown` context+compute, file-backed vs anonymous split, headroom/cgroup facts; verify drop/unload cleanup/quiescence; publish sanitized evidence.
- **Exit conditions:** target load + bounded context admission/residency evidence **or** precise typed fail-closed rejection with cause; all-tensor host/file-backed status and exact counts; measured memory/effective config within policy; cleanup/zero-residue outcome; documented provider/native failures handed off through existing Hub; no inference or N3 claims.
- **Why first:** M2-A is the shortest defensible probe of whether NemoChonk can actually be loaded/controlled on the adopted baseline; without target load/context there is no way to measure M3 state facts or validate tokenizer/inference paths. M3 measurement then follows M2-A context facts; M4 tokenizer validation is a separate parallel/next gate under its own authorization; M6/N3 remains last.

**Other M2/M3/M4 dependencies:** M2 missing target load/all-tensor residency/memory/effective-config/cleanup; M3 missing authoritative per-layer hybrid-state facts/measurement; M4 missing target tokenizer build/load/encode/decode/parity; M6/N3 requires all of M1–M4 evidence plus explicit separate N3 authorization. **No completion date is estimated.**

**Evidence that would materially raise readiness:** target model loads and opens context under bounded CPU; all 1,048 tensors verified host/file-backed (or documented); measured effective config/memory/cleanup within admission; authoritative hybrid state bytes/bounds accepted; `tekken-num3` encode/decode/parity validated or explicit-token boundary authorized; minimal deterministic decode/logits/finite checks and zero-residue cleanup demonstrated; only then can N3 be responsibly considered. **Evidence required before claiming NemoChonk actually runs with RAMforge:** all end-to-end gates READY on the actual target artifact under explicit authorization, including minimal inference, deterministic outputs, cleanup, and target tokenizer/text decision; manual validation remains NOT TESTED unless separately performed.

---

## 11. Authorization and validation limitations

- **Authorized in this mission:** RAMforge production pin/migration, canonical native CPU/CUDA rebuilds, production relink/tests, documentation/report, RAMforge commits/publication, issue #30 and Hub synchronization.
- **Not authorized/performed:** forgeCORE/llama.cpp/ggml/forge-sys/Studio edits; NemoChonk artifact load/context/tokenizer execution/inference; CUDA model execution or hardware acceptance testing; N3; M2/M3/M4 implementation/validation; manual validation; async/dynamic GPU expert work.
- **Validation separation:** source/API compatibility (reviewed N2.3), production build/ABI/linkage (verified), non-model CPU/CUDA-linked workspace tests (verified), provider fixture/hardware evidence (reused at provider scope, not independently repeated), target-model validation (none; NOT TESTED), manual validation (NOT TESTED), NemoChonk execution (NOT TESTED). CUDA build/link success is not hardware/model validation.
- **Formatting/lint baseline:** existing pre-existing formatting differences were left untouched; scoped changes were validated; plain Clippy exit 0 with known warnings; no strict `-D warnings` claim.
- **No private paths/credentials** are published in this report or Hub.

---

## 12. Final repository and Hub state

**Published RAMforge state:**
- **Report:** `docs/research/M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md` (this commit).
- **Commits:** implementation/adoption `857d851601f219910f94d4ecfaaf7d131bf99da2` (`feat(runtime): adopt forgeCORE N2.3 and b13531 native baseline`); current references/indexes `eb37187f936783956422ea313cd328362216dc86` (`docs: align current references and M1 indexes with N2.3 adoption`); reporting commit containing this file (final HEAD/public synchronization recorded in issue #30 and Hub).
- **RAMforge issue #30:** closed/Done for adoption scope (Project item `PVTI_lAHOBCifs84BwXpczhUEpmE`); final comment/readback records exact final HEAD/evidence.
- **Shared Hub / Project #6:** existing parent phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` remains **In Progress** (M2–M4 still open dependencies); existing M1 item `PVTI_lAHOBCifs84BwXpczhT5-S4` marked **Done** (M1 production adoption complete/closed); M2 `PVTI_lAHOBCifs84BwXpczhT5-WE`, M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk`, M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` remain **Blocked**; existing phase/M1/M2–M4 bodies and Project #6 README synchronized with adoption evidence and the ~34% NemoChonk readiness assessment (not execution readiness).
- **Provider authority:** forgeCORE N2.3 issue #13 closed/Done `2026-12-22T17:04:28Z` (final comment `https://github.com/NeonMC23/forgeCORE/issues/13#issuecomment-7960003193`; item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done); no provider changes or new handoff created.
- **Worktree:** clean `main` after push, local/origin/public match; production pin/native/manifest/verifier/runtime metadata all reflect adopted N2.3 baseline above.
- **Downstream:** M2, M3, M4 remain Blocked pending their own separately authorized evidence; M6/N3 remains NO-GO/not authorized. **Manual validation: NOT TESTED. NemoChonk execution: NOT TESTED.**

- **Manual validation: NOT TESTED. NemoChonk execution: NOT TESTED.**


---

## 13. M2-A NemoChonk bounded CPU load addendum (2026-12-23)

The authorized M2-A target-specific validation was subsequently performed against the actual read-only NemoChonk artifact on this adopted N2.3 baseline: metadata inspection succeeded; native target source/compiled `llama_model_nemochonk` symbols were confirmed (source/compiled evidence only); bounded CPU `serve --bounded-cpu` (context 64/batch 1/ubatch 1/seq 1/f16/threads 2/CPU-only) rejected at admission with **`required_resources_unknown`** before tokenizer/native model load because of 32 zero per-layer KV entries and unknown SSM/indexer non-KV state bytes. No model load/context/tensor-residency/effective-context/tokenizer/inference/CUDA occurred; failure path was clean with no residue and artifact unchanged. M2 remains Blocked pending M3 authoritative hybrid-state facts; M3/M4 remain Blocked; N3 remains NO-GO; readiness remains ~34%. Report: [`../M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md`](../M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md) (issue #31 / item `PVTI_lAHOBCifs84BwXpczhUFl8g`). Manual validation/NemoChonk execution NOT TESTED.

---

## 14. M3-A NemoChonk hybrid-state accounting addendum (2026-12-23)

M3-A subsequently established authoritative source-derived NemoChonk hybrid state semantics and implemented RAMforge accounting (adopted `b13531` source; no target model/context/tokenizer load). At requested context 64 (effective 256 cells, F16), actual target metadata-only probes report **59,441,152 B** total context state: attention KV **2,097,152 B**, indexer cache **524,288 B**, recurrent/SSM state **56,819,712 B**, with no unknown requirements (`certainty=estimated`). Failure-closed `RequiredResourcesUnknown` remains for unsupported variants/architectures. This removes the earlier hybrid-state accounting unknown as a pre-load admission blocker; the hybrid state semantics area (weight 12) rises from 10% to ~55% in the weighted readiness method above, updating overall demonstrated technical readiness to **~39%** (range ~32–45%, medium-low confidence, not execution probability; end-to-end load/inference remains 0%). **M3 source-fact/accounting outcome is complete**; **M2 remains Blocked** pending a separately authorized M2-A retry to validate predicted state bytes/effective config/cleanup against native `Context::memory_breakdown`; **M4 remains independent/Blocked**; **N3 remains NO-GO**. Report: [`../M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md`](../M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md). Manual validation/NemoChonk execution NOT TESTED.
