# Provider Compatibility Decision — RAMforge Pin `55166f9` vs forgeCORE Public `635cc40`

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream
**Status:** **PROPOSED RECOMMENDATION / NO PIN CHANGE AUTHORIZED OR PERFORMED**
**Observed state:** RAMforge `main` `49b2521` base / `dc84cb1c407ef203de552696f7566408e9e75de2` design publication; pin `55166f98327187c45be245c7b734e90555ab2192`; forgeCORE public `main` at initial architecture inspection `635cc40de1f7661694439f9933b3e6122aa7c35c` (code/contract baseline `55166f98...`, read-only), later docs-only independent provider proposal `fe7bb2efc0de59d41c35396fd2b084b581fc2ed4`, provider response `d5528eb8c57abb99e642cb0eed5daac8c2a467ee`, and final provider resolution `73d2610d24a0afe5a722d0c0b3698d7d5ab2e484` (direct Q-01..Q-14 answers/contract matrix/phase plan/ADR/evidence/resolutions; no code/API/native change). Initial stabilization/tree observations are dated to the inspected commits below; no forgeCORE or RAMforge code/pin/native changes were made here.
**Native substrate:** upstream llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`. RAMforge pinned tree: 13 forgeCORE patches / 29 changed files (last patch 0013; verifier expectations reported at that revision). forgeCORE public `main`: 14 patches / 29 changed files after additive `0014-paged-kv-metadata-stream-ordering.patch`.
**Manual validation:** **NOT TESTED**. No builds, tests, native replay, pin/lock edits, model loads or hardware runs were executed in this design mission.

## 1. Decision summary

| Question | Finding / recommendation |
|---|---|
| Does RAMforge currently pin provider `55166f9`? | **Yes**, unchanged in `Cargo.toml`, `Cargo.lock` and dependency contract test; no local path override/direct native FFI. |
| What changed above the pin? | forgeCORE public `main` `635cc40` contains stabilization implementation fixes and native patch 0014 (14 patches / 29 files). Public API/ABI/contract versions are reported unchanged; implementation behavior/native manifest differ. |
| Are those fixes identical at the pin and provider main? | **No.** RAMforge's pinned build lacks the stabilization fixes/patch 0014 present at public `635cc40` (`XR-01`/`XR-05`). |
| Do the fixes resolve the future async contract or all blockers? | **No.** `635cc40` improves native cleanup/retention/body ordering and adds patch 0014, but there is still no async expert transfer-job contract, no in-flight CUDA cancellation, no completion-time counter correction, and deferred blockers `D01`–`D11` remain. |
| Does this design mission change the pin? | **No.** Design and documentation only. |
| Explicit recommendation | **Keep the current pin `55166f9` during this bounded architecture-design phase. Before any async contract or pipeline implementation (and before overlap work relies on corrected native lifecycle/ordering), conduct a separately authorized RAMforge provider-adoption phase to adopt forgeCORE `635cc40` (or an independently verified equivalent) with a rebuilt/verified 14-patch native tree and regression validation. Otherwise implementation relying on those corrected behaviors remains NO-GO / requires explicit documented risk acceptance in a separate decision.** |

> **Boundary of this recommendation:** it is not authorization to change the pin, build, tests, lockfile, native verifier, patches, or runtime code. It is a proposal for a separate decision/phase. Design documents are written to be **baseline-conditional**: statements about corrected provider behavior describe public `635cc40`, not what RAMforge currently builds at `55166f9`.

**Provider-side corroboration observed after initial inspection:** forgeCORE's docs-only independent proposal `fe7bb2efc0de59d41c35396fd2b084b581fc2ed4`, provider response `d5528eb8c57abb99e642cb0eed5daac8c2a467ee`, and resolution `73d2610d24a0afe5a722d0c0b3698d7d5ab2e484` include `docs/PROVIDER_COMPATIBILITY_DECISION.md` whose explicit outcome is **`ADOPTION REQUIRED BEFORE IMPLEMENTATION`** (rejecting `CURRENT PIN SUFFICIENT`/`CONDITIONAL` and explaining fixture/RTX matrix, native rebuild steps and risk). The `IMPLEMENTATION_PHASE_PLAN.md` Stage 0 also places RAMforge provider adoption as a required separate milestone before implementation relying on corrected behavior. This independently aligns with RAMforge's recommendation and is part of the mutually acknowledged provider-response convergence record: keep pin during design, separately authorize provider adoption/native rebuild/validation before implementation relies on corrected provider behavior; no pin/native change is made or authorized here.

## 2. Exact provider change set above pin

The public forgeCORE stabilization series (`55166f9..635cc40`) reports the following commits:

| Commit | Theme | Relevance to proposed async pipeline | Present in RAMforge pin `55166f9`? |
|---|---|---|---|
| `f4dc835` | Synchronize context teardown and fail closed on cleanup errors; restore pre-existing expert group bindings on callback rollback. | **High.** Async failure/drain/abort requires context teardown not drop state while observers/execution could still access it; callback rollback snapshots matter to publication/rollback semantics. | No. |
| `c1152ba` | Retain staging buffers on async failure; deferred Drop; release retained primary context state. | **High.** Relevant to staged/async transfer failure retention and cleanup ownership, including RAMforge staged paths. | No. |
| `5bc71f2` | Fail closed on native GPU free/destroy errors; close keepalive race in runtime shutdown. | **High.** Relevant to release completion, shutdown/drain and preventing buffer destruction while concurrent work may still use it. | No. |
| `6265757` | Order paged-KV metadata upload/free on CUDA stream; adds native patch `0014-paged-kv-metadata-stream-ordering.patch`. | **High for metadata/non-blocking stream safety and manifest compatibility; initial async expert pipeline excludes paged-KV scope, but pinned native tree/verifier differs from provider main.** | No. |
| `9a0ec47` | Retain synchronous paged-KV work and harden copy/COW failure paths; sync native committed-token state for model COW. | **High only if paged-KV/COW is in scope; initial async expert scope excludes paged-KV/COW. Still relevant to existing M3 paged-KV behavior and regression baseline.** | No. |
| `7e9de2b` | Restore pre-existing expert bindings on callback/window rollback. | **Medium–High.** Directly relevant to publication/binding rollback around demand windows if reuse occurs; helps avoid stale/partial group state on error. | No. |
| `eddaba5` | Strict Clippy/test hygiene and async lifecycle race removal. | **Medium (correctness/test hygiene).** Relevant to validation reproducibility of async handles; not a substitute for new contract design. | No. |
| `635cc40` | Documentation/evidence publication (audit, remediation, readiness, contract matrix, ADR, evidence). | **Medium for coordination/evidence.** Updates provider readiness status and documents deferred blockers; no runtime fix itself. | Docs snapshot differs; provider docs still cite RAMforge at historical `1bb3cfe` pending documentation follow-up. |

Native/source diff summary reported by reconciliation: modified `crates/forge-core/src` files covering context, context/GPU paged-KV, context paged-KV, GPU runtime, GPU expert/expert demand, GPU paged-KV, native streaming; `crates/forge-staging` Rust/native runtime/staging files (including GPU runtime, staging C++/header/lib); tests, docs/evidence, `patches/native-manifest.json` and patch 0014. No provider public contract-version constant or C layout changes were reported in stabilization docs/evidence; **this must be independently verified during any adoption campaign, not assumed solely from docs**.

## 3. Differences relevant to the future async design

### 3.1 Required for behavior the future pipeline will rely on

The proposed pipeline depends on native resources remaining retained/never freed while asynchronous work may access them, clean fail-closed teardown/drain, and accurate completion/ownership behavior. Therefore:

- **Context teardown synchronization/fail-closed cleanup (`f4dc835`)** is necessary for shutdown/model lifecycle guarantees. Designing a pipeline with async outstanding work on top of a provider revision lacking this fix would directly undermine fail-closed unload behavior.
- **Staging async failure retention/deferred Drop/shared primary-context protection (`c1152ba`)** is relevant to staged host↔device transfer cleanup and ownership on failure. RAMforge's staged pipeline exists; future async staging would extend similar ownership patterns.
- **GPU runtime free/destroy fail-closed and keepalive race fix (`5bc71f2`)** is necessary before relying on release/safety observations around concurrent work/shutdown.
- **Rollback snapshot fixes (`f4dc835`, `7e9de2b`)** are relevant to safe rollback after expert binding/publication failure; without them the proposed publication gate's fail-closed claims would be weaker.
- **Patch 0014 metadata stream ordering** is coupled to provider native manifest correctness for paged-KV metadata. The initial async expert pipeline explicitly excludes paged-KV, but if the provider baseline is adopted for any broader work or if the provider's 14-patch manifest becomes the common baseline, RAMforge must rebuild/verify the exact tree rather than mixing a 13-patch native artifact with 14-patch provider code.

### 3.2 Useful but scoped/excluded for initial async expert pipeline

- **Paged-KV copy/COW/synchronous retention/token sync (`9a0ec47`, `6265757`)** pertains primarily to paged-KV/COW. The initial async expert pipeline excludes populated model paged-KV fork, generic `Memory` mutation during paged-KV, and COW byte-rollback dependency. Existing synchronous paged-KV paths still benefit from fixes during regression validation; adoption regression should preserve them.
- **Raw-FFI/event-ownership hardening (`D04`, `D05`, `D07`, `D11`)** is not addressed by this stabilization series as completed contract work; RAMforge consumes safe APIs only and initial scope remains single-device/owner-thread. Multi-device/raw-FFI/endurance claims remain out of scope.

### 3.3 What provider main still does not provide

Even at `635cc40`:

- no additive versioned asynchronous H2D expert-transfer job contract with owned/leased host staging lifetime across decode steps;
- no in-flight CUDA cancellation completion guarantee; pending operation cancellation remains unsupported;
- no completion-time async consumption-counter correction (`D06`);
- no resolution of populated model-level paged-KV fork (`D01`), generic `Memory` mutation during active paged-KV (`D02`), concurrent native single-call group atomicity (`D03`), COW spare-byte rollback (`D08`), same-generation/OOM atomicity (`D09`), read-only/range validation (`D10`), or bounded tracking history (`D11`);
- no in-process device reset/device-loss recovery or hardware fault-injection/overlap proof.

Thus `635cc40` adoption is a **provider-baseline prerequisite**, not a substitute for the shared async contract/design.

## 4. Compatibility impact and required verification evidence

### 4.1 Public API/ABI compatibility assessment (source/documentation inspection)

| Compatibility area | Current assessment | Required evidence before adoption |
|---|---|---|
| Public Rust API signatures/types | Provider stabilization reports no public API/contract-version change; diff summary touches internals and staging native/implementation files. | Independent API/source diff review and compile against RAMforge adapter; dependency contract test updated only in authorized adoption campaign. |
| Public contract versions | Existing contract versions remain `1` across provider stabilization per docs/evidence. | Confirm all constants/enums/layout tests still match at chosen commit; no silent semantics mismatch. |
| C ABI/layout | Provider reports no change to public C ABI/layouts; native patch 0014 modifies CUDA behavior/metadata ordering, not interfaces per provider docs. | Rebuild and run provider/native ABI/layout tests; verify RAMforge uses safe API only. |
| Dependency pin/lock/contract test | RAMforge currently pins `55166f9` in `Cargo.toml`, `Cargo.lock`, `forgecore_dependency_contract.rs`; must not change in this design mission. | Adoption phase updates all together coherently with explicit coordination/handoff. |
| Native series/manifest | RAMforge tree/verifier reflects 13 patches/29 files and pinned artifact expectations (reported reference CUDA SHA at pin); provider main is 14 patches/29 files with patch 0014. | Fresh native tree built from chosen upstream pin + provider manifest; hash-check/verify-applied/verify-series; rebuild CPU/CUDA; update RAMforge verifier expectations/reference artifact hash only in adoption phase; no mixed 13/14 tree. |
| Provider/consumer evidence currency | Provider docs cite RAMforge `1bb3cfe` (real DeepSeek evidence historical); RAMforge current docs reconcile at `49b2521`; real DeepSeek result was not rerun at `061bdf6`. | Qualify historical evidence in docs; re-run relevant real-model/fixture tests on adopted pin in separate validation campaign; manual validation remains NOT TESTED unless executed. |

### 4.2 Required RAMforge regression validation in a future adoption phase

At minimum, a separately authorized adoption campaign should record:

1. Fresh native tree build from the provider's pinned upstream + exact patch manifest; CPU and CUDA libraries; manifest hash/apply/verify-series checks (14 patches/29 files for `635cc40` baseline); updated RAMforge native verifier aligned to the chosen manifest/artifact.
2. Workspace compile/check, strict Clippy/format, dependency contract test updated coherently with pin; no direct FFI/path override.
3. Existing workspace CPU tests and focused unit/contract tests for host/device budgets, staging cleanup, staged pipeline failure/abort/commit paths, expert cache/dynamic callback, external expert release, async operation completion, deferred release, GPU operational cleanup/shutdown, supervisor/journal.
4. Hardware validation on available RTX fixture(s): GPU foundation/backend, staging/rollback/failure-injection where feasible, callback CUDA demand/fallback, quiescent external experts, async/deferred-release/ownership suites, and real DeepSeek Q4_K_M partial-offload regression if local model environment is explicitly provided (no downloads/copies/relocations). Existing tests quoted historically are not re-executed here.
5. Failure-path verification plan for provider fixes relevant to async (`VG-01`/`VG-02`): context teardown cleanup error, staging post-stage/transfer failure retention, runtime free/destroy error, deferred release safety; mark hardware-injection limitations explicitly if unavailable.
6. Documentation/Hub update with exact commit/HEAD, provider baseline, native manifest, validation commands/results, evidence classification and known limitations.

No test suite/build/native command was run in this design mission; these are acceptance expectations for a future separately authorized phase.

## 5. Risks of designing against one baseline and implementing against another

| Risk | Impact | Mitigation |
|---|---|---|
| **Design assumes `635cc40` corrected teardown/retention/ordering but implementation stays on `55166f9`.** | Async cleanup/drain/publication rollback assumptions may be false; release/keepalive races and teardown ordering defects remain; patch 0014 absent. | Treat design as conditional; block implementation reliant on corrected behavior until separate adoption decision/validation establishes a suitable baseline or explicitly documents acceptable narrow risk. |
| **Adopting `635cc40` only at implementation time without prior compatibility/regression planning.** | API/source compatibility, verifier/manifest mismatch, native artifact rebuild and unexpected behavior regressions could surface late and derail schedule/safety. | Separate adoption phase with exact revision/manifest, compile/API diff, native rebuild, verifier alignment, CPU/hardware regressions and Hub handoff before contract implementation. |
| **Mixing 13-patch RAMforge verifier/native artifact with 14-patch provider code/docs.** | False verification; runtime/native mismatch; metadata stream ordering absent/present inconsistently; confusing evidence. | Single verified native manifest per pinned provider revision; update verifier/reference artifact atomically with pin in adoption phase; never claim 14-patch behavior on 13-patch tree. |
| **Provider docs/evidence cite historical RAMforge `1bb3cfe` while current consumer is `49b2521`.** | Reviewers may overstate real-model evidence currency or assume pin includes fixes. | Maintain exact dated observations in RAMforge docs/Hub; forgeCORE documentation follow-up handoff remains open; adoption phase reruns current evidence needed for implementation gate. |
| **Assuming `635cc40` resolves deferred blockers/new async contract.** | Pipeline could depend on populated fork/generic Memory/cancellation/completion-time counters not guaranteed by provider. | Preserve exclusions/conditions in [`RAMFORGE_FORGECORE_BOUNDARY.md`](RAMFORGE_FORGECORE_BOUNDARY.md) and [`OPEN_ARCHITECTURE_QUESTIONS.md`](OPEN_ARCHITECTURE_QUESTIONS.md); no implementation until convergence and prerequisites. |
| **Designing paged-KV/fork or COW rollback into async scope prematurely.** | Conflicts with provider `D01`/`D02`/`D08` blockers and existing RAMforge workaround conflict (`XR-02`). | Explicit initial-scope exclusion and fail-closed guard requirement; require provider contract/evidence before widening scope. |

## 6. Explicit recommendation and action ownership

**Recommendation:**

1. **Keep the current pin `55166f98327187c45be245c7b734e90555ab2192` for the duration of this bounded architecture-design campaign.** Do not change `Cargo.toml`, `Cargo.lock`, dependency contract test, native verifier, patches or runtime code. This design phase is documentation/architecture only and does not require or authorize a pin change.
2. **Propose a separate, explicitly authorized RAMforge provider-adoption phase before async transfer contract implementation or any pipeline/overlap implementation relies on provider stabilization behavior.** That phase should target forgeCORE public `635cc40` (or a later/verified equivalent) with unchanged public API contract verification, a jointly agreed compatibility evidence note, a fresh 14-patch/29-file native rebuild/verification, updated RAMforge native verifier/reference artifact expectations, and CPU/hardware regressions including the existing staged/expert/paged-KV/async release paths.
3. **Do not proceed to implementation on the old pin for behavior that assumes the corrected provider baseline.** If the separate owner decision deliberately keeps `55166f9`, the affected implementation/overlap guarantees must remain explicitly blocked or have documented accepted limitations; they cannot be described as using `635cc40` fixes.
4. **Action owner:** RAMforge engineering conversation owns the separate pin/adoption decision and validation campaign; forgeCORE maintains provider contracts/docs and acknowledges the baseline/contract through the Hub. No action in this design mission changes the pin.

## 7. Non-claims

- Exact provider contract versions/API/ABI behavior at `635cc40` are cited from provider docs/reconciliation evidence inspected read-only; they were not independently re-run or binary-diffed here.
- Existing test counts at `55166f9`/`061bdf6`/`635cc40` are historical quoted evidence at their recorded revisions; not re-executed in this mission.
- No pin change, dependency update, native patch/build, model change, API/ABI change, runtime behavior change or implementation authorization is made by this document. Manual validation **NOT TESTED**.
