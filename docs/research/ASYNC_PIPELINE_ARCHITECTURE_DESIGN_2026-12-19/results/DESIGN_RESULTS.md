# Design Results — RAMforge Async Pipeline Architecture

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream  
**Date:** 2026-12-19  
**Owning repository:** `NeonMC23/RAMforge` only (design/documentation/coordination; forgeCORE read-only)  
**Manual validation:** **NOT TESTED** (no manual validation procedure was executed).

## 1. Scope and status

**Executed:** read-only cross-repository architecture/source/Hub inspection; RAMforge architecture/lifecycle/boundary/compatibility/question/phase/evidence/results documentation; RAMforge-owned Hub tracking/shared parent/handoff; RAMforge documentation index/roadmap references as necessary.

**Not executed / not authorized:** async transfer pipeline, scheduler, prefetch engine, transfer jobs/queues, public API/ABI, runtime behavior, native/CUDA code or patch, dependency pin/lock change, model download/copy/mutation, tests/builds/native verification/hardware runs, implementation authorization. No forgeCORE/Studio/root/llama.cpp files or issues were modified by RAMforge beyond RAMforge-owned Hub/item creation and read-only forgeCORE inspection.

**RAMforge workstream result:** architecture documented and Checkpoint 1 handoff issued to forgeCORE through Project #6. **Shared contract status:** all new shared contract elements remain **UNRESOLVED** (or recorded **CONFLICT** for existing populated-fork/generic-memory workaround vs provider `D01`/`D02`) until forgeCORE responds and Checkpoints 2–4 occur. No cross-repository agreement is claimed.

**Readiness:** bounded asynchronous architecture design remains **GO WITH PREREQUISITES**; async transfer contract implementation, pipeline implementation, real-hardware SSD→RAM→VRAM overlap and production-readiness claims remain **NO-GO**. Existing readiness gate is unchanged, and this design record does not authorize implementation.

## 2. Inspected state (before documentation commit)

| Repository | Inspected revision | Pin / native series | State |
|---|---|---|---|
| RAMforge | `main` `49b25214df0058e1ce81e680a4f1c01e24190ead` | forgeCORE pin `55166f98327187c45be245c7b734e90555ab2192` in `Cargo.toml`, `Cargo.lock`, dependency contract test; upstream native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + pinned 13 patches / 29 files | Clean worktree, `origin/main` and remote match at start; only branch `main`; tags `alpha-0.1.0`, `alpha-0.6.3`; no direct native FFI/path override. |
| forgeCORE (read-only) | public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c`; contract/code baseline `55166f98327187c45be245c7b734e90555ab2192` | Same upstream `v0.5.0`; public main 14 patches / 29 files after additive `0014-paged-kv-metadata-stream-ordering.patch`; provider fixes/0014 not adopted by RAMforge pin | Read-only source/docs inspection; no forgeCORE writes; no later public commit observed at refresh. |

Exact evidence/source listing: [`DESIGN_EVIDENCE_INDEX.md`](../DESIGN_EVIDENCE_INDEX.md).

## 3. Deliverables created

Under `docs/research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/`:

- `RAMFORGE_ARCHITECTURE.md` — end-to-end 12-stage architecture, component responsibilities, admission/budget model and behavior matrix, scheduling/backpressure, SSD→RAM staging, RAM→VRAM policy, runtime integration and explicit exclusions.
- `TRANSFER_LIFECYCLE.md` — three separate state axes (job/transfer, ledger, native resource/binding), proposed lifecycle states/transitions, cancellation request vs completion, error/partial-transfer model, leases/retention, accounting transitions, observability, shutdown/device-loss and lifecycle acceptance criteria.
- `RAMFORGE_FORGECORE_BOUNDARY.md` — responsibility mapping, required provider guarantees, evidence-backed provider limits, checkpoint-1 convergence register with statuses/decision owners and current conflicts/unresolved items.
- `PROVIDER_COMPATIBILITY_DECISION.md` — exact pin vs provider-main differences, relevance to async contract, compatibility/native/regression requirements, design-vs-implementation baseline risks and explicit recommendation.
- `OPEN_ARCHITECTURE_QUESTIONS.md` — 14 provider questions (Q-01..Q-14) with evidence/impact/required decision/proposed RAMforge position/OPEN status, plus RAMforge internal policy questions Q-RF-01..Q-RF-06; handoff/convergence tracking.
- `IMPLEMENTATION_PHASE_PLAN.md` — future phases D0/C1/P0/I1/I2/I3/V1/P1 with dependencies, deliverables, acceptance criteria, validation gates and explicit non-authorization/no-code status.
- `DESIGN_EVIDENCE_INDEX.md` — exact inspected state/commands/sources/evidence classes/quoted historical evidence/gaps/limitations.
- `results/DESIGN_RESULTS.md` — this record.

RAMforge repository documentation updates (planned as part of this mission): `docs/README.md` index entry for this architecture design directory; `docs/roadmap/DEVELOPMENT_ROADMAP.md` dated note pointing to design deliverables and reaffirming no implementation phase/milestone completion. No runtime/test/pin/native/model file changed.

## 4. RAMforge architecture summary

- **Stages:** demand identification → SSD source/read admission → host staging allocation/ownership → SSD→RAM read → host validation/readiness → VRAM capacity admission → RAM→VRAM transfer → native completion observation → resource publication/binding → inference consumption → release/eviction/reuse → error recovery/shutdown. Every stage defines responsible layer, conceptual inputs/outputs, ownership before/after, preconditions, completion, failures, retained resources, accounting effects, backpressure and observability.
- **Ownership boundary:** RAMforge owns policy/orchestration/budgets/staging/scheduling/lifecycle/supervision/diagnostics/recovery policy; forgeCORE owns native allocations/identity/generations/leases/retention/synchronization/completion/validation/D2D/COW/native failure/quarantine; shared boundary covers job identity/generation, submission/completion/cancellation/errors, resource/lifetime ownership, accounting facts, drain/device-loss and versioning.
- **Accounting:** explicitly separates Requested / Reserved / Allocated / Committed / In-flight / Completed / Released / Quarantined (plus PendingRelease) across separate host and device ledgers; submission/completion/publication/release/physical destruction are distinct; pending-release/quarantine remain charged and excluded from available capacity; native outside-ledger allocations are never counted as RAMforge bytes.
- **Scheduling/backpressure:** demand-priority foreground transfers, bounded queues/bytes/in-flight limits, safe coalescing only on same identity/generation key, aging/starvation prevention, speculative hints secondary/optional, explicit backpressure/rejection matrix, no eviction of in-flight/pending/unproven resources, fail-closed uncertainty/no in-place retry.
- **Paged-KV/COW exclusions:** initial async scope excludes populated model-level GPU paged-KV fork (`D01`/`XR-02`), generic `Context::memory()` mutation during active GPU paged-KV (`D02`), concurrent cross-thread group mutation requiring native single-call atomicity (`D03`) and paged-KV COW byte-level rollback dependence (`D08`) unless forgeCORE agreement/evidence resolves them. Existing synchronous paged-KV/COW behavior is preserved and not weakened.

## 5. Provider compatibility recommendation

**Recommendation:** keep the current pin `55166f98327187c45be245c7b734e90555ab2192` for this bounded architecture-design phase (no pin/native/runtime change), and propose a **separately authorized RAMforge provider-adoption phase** before async transfer contract implementation or pipeline work relies on corrected provider behavior. That adoption phase should target forgeCORE public `635cc40` (or independently verified equivalent), complete API/ABI compatibility verification, rebuild/verify the 14-patch/29-file native tree, update RAMforge native verifier/reference expectations, and run CPU/hardware regressions. Public API/contract versions are reported unchanged, but implementation fixes and patch 0014 are absent at the current pin; designing assumptions from `635cc40` but implementing on `55166f9` is explicitly a blocking risk. See [`PROVIDER_COMPATIBILITY_DECISION.md`](../PROVIDER_COMPATIBILITY_DECISION.md).

## 6. Questions and Hub synchronization status

- **RAMforge tracking:** issue #15 (`https://github.com/NeonMC23/RAMforge/issues/15`), Project #6 item `PVTI_lAHOBCifs84BwXpczhTEUVs` (Owner RAMforge, Repository Scope RAMforge, Workstream Architecture, Work Type Architecture, Priority High, Roadmap Milestone `ASYNC-PIPELINE-ARCHITECTURE-DESIGN`), start comment `#issuecomment-7872913659`.
- **Shared campaign parent:** Project #6 item `PVTI_lAHOBCifs84BwXpczhTEUfs` (`ASYNC-PIPELINE-ARCHITECTURE-DESIGN — shared architecture campaign parent`, DraftIssue, Owner Shared, Repository Scope Cross-repository, Workstream Architecture, Work Type Architecture, Priority High, Status In Progress). Existing broader proposed item `PVTI_lAHOBCifs84BwXpczhS33O4` remains Backlog/unpromoted.
- **Checkpoint 1 handoff to forgeCORE:** RAMforge issue #16 (`https://github.com/NeonMC23/RAMforge/issues/16`), Project item `PVTI_lAHOBCifs84BwXpczhTEbhA` (Owner RAMforge, Repository Scope Cross-repository, Workstream Architecture, Work Type Architecture, Priority High, Status In Progress); handoff status **OPEN** awaiting forgeCORE provider-side architecture/response to Q-01..Q-14. No duplicate campaign parent created; existing #10 is notified/retained as historical coordination context.
- **Checkpoint status:** **Checkpoint 1 complete for RAMforge workstream** (independent proposal + questions published). **Checkpoint 2 pending** (no forgeCORE provider response yet; no provider answer invented). **Checkpoint 3 not started** (convergence classifications cannot be finalized without forgeCORE response; existing fork/memory conflict remains recorded). **Checkpoint 4 not started** (shared contract not agreed; final shared architecture requires both owners' acknowledgment).
- **Provider workstream observed:** forgeCORE issue #6 (`https://github.com/NeonMC23/forgeCORE/issues/6`), Project item `PVTI_lAHOBCifs84BwXpczhTEVJw` (Owner forgeCORE, Repository Scope forgeCORE, Workstream Architecture, Work Type Architecture, Priority High, Status In Progress) created `2026-12-19T19:00:12Z` stating forgeCORE-only provider architecture/native-contract design scope. No provider proposal/answers to Q-01..Q-14 and no new forgeCORE public commit were observed (public `main` remains `635cc40de1f7661694439f9933b3e6122aa7c35c`). RAMforge modified no forgeCORE files/issues/Project fields.
- **Hub README/register/journal:** updated at mission start and checkpoint-1 progress/final synchronization; current-state/operational journal record exact design state, commit/push, handoff issue #16, provider workstream #6 observation and pending provider response. Final Hub readback is recorded in issue #15 final comment/addendum and Project #6 journal. All new shared contract boundaries remain unresolved/unagreed until forgeCORE explicitly acknowledges.

## 7. Commands and inspections executed

Documentation/architecture/coordination commands only; no build/test/native/hardware commands were run.

| Area | Commands / inspections | Result |
|---|---|---|
| RAMforge Git state | `git status --short --branch`, `git rev-parse HEAD`, `git rev-parse origin/main`, `git remote -v`, `git branch -a`, `git tag --list`, `git log`, `git show --stat HEAD`, `git diff --name-only`, `git diff --check`, `git ls-remote` (HTTPS credential helper) | Clean `main` at `49b2521` before mission; pin/native verifier inspected; docs commit `dc84cb1` fast-forward pushed; final diff restricted to 10 docs files; no code/API/ABI/pin/native/model changes. |
| Repository/GitHub refresh | `gh api repos/NeonMC23/RAMforge/commits/main`, `gh api repos/NeonMC23/forgeCORE/commits/main`, `gh api repos/NeonMC23/forgeCORE/commits?per_page=12`, `git -C <provider-read-only-tree> diff --name-only 55166f9..635cc40` | Confirmed RAMforge `49b2521`, forgeCORE public `635cc40`, pinned baseline `55166f9`, provider diff and patch `0014` manifest difference; no provider writes. |
| Dependency/native inspection | Static reads of `Cargo.toml`, `Cargo.lock`, `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`, `scripts/verify-native-r124.sh` | Pin `55166f9` in manifest/lock/contract test; verifier expects 13-patch/29-file series/patch 0013/reference CUDA SHA; no direct FFI/path override. |
| Architecture/runtime source inspection | Static reads/greps of `host_staging.rs`, `inference_service.rs`, `staging_plan.rs`, `expert_cache.rs`, `weight_streaming.rs`, `async_streaming.rs`, `device_budget.rs`, `shared_budget.rs`, `cuda_dynamic_expert.rs`, `cuda_external_experts.rs`, `cuda_paged_kv.rs`, `forgecore.rs`, `gpu_operational.rs`, `gpu_admission.rs`, `runtime_intel/supervisor.rs`, `crates/ramforge-core/src/memory.rs` | Grounded implemented baseline, ownership, staging/budget/lifecycle limits and failure behavior; used to separate existing facts from proposals. |
| Prior evidence/read-only provider inspection | Read reconciliation (`CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19`), stabilization docs, Hub protocol/README, `docs/README.md`, `docs/FORGECORE_INTEGRATION.md`, roadmap; read-only provider docs/source at `635cc40` (`ASYNC_PIPELINE_READINESS`, audit/remediation/ADR/matrix, callback demand, R13/R14/R15, streaming/paged contracts, roadmap, native streaming/gpu/async/expert source, patch 0014/manifest) | Evidence/constraints and provider gaps documented; historical validation counts quoted only, not re-executed. |
| Documentation validation | Python static checks over new deliverables and changed docs index/roadmap: required file presence, relative Markdown links, stage/field completeness, question/convergence/phase tables, accounting-term presence, forbidden local/private path/secret/artifact scan, revision consistency | 8 deliverables present; 29 relative links/0 missing; 12 stage blocks each contain all 10 required stage fields; 14 provider questions + 6 RAMforge policy questions OPEN; 17 convergence rows; 8 phases with acceptance criteria; no local absolute paths/secrets; revision/pin consistent; `git diff --check` pass. |
| Hub/issue synchronization | `gh project field-list`, `gh project item-list`, `gh project item-add`/`item-edit`, GraphQL ProjectV2 readme read/update/readback, `gh issue create`/`edit`/`comment`/`close`, issue/Project field readback | Created tracking #15, shared parent item, handoff #16; updated Project fields/README/journal; posted start/progress/final comments and #10 notification; closed #15 completed; readback confirmed exact README match, #15 Done/closed, #16 OPEN/In Progress, parent/forgeCORE #6 In Progress; no forgeCORE edits. |
| Execution classification | No `cargo test`, `cargo check`, build, native verifier run, model load, CUDA/hardware run, calibration or manual validation | Manual validation **NOT TESTED**; all test/native counts in evidence index are quoted historical results at stated revisions. |

## 8. Validation performed

Documentation/coordination validation only (no tests/builds/native/model/hardware runs):

- All eight required deliverables present under the exact dated directory.
- Relative Markdown links and cross-references validated across deliverables and updated RAMforge docs index/roadmap notes (0 missing).
- Architecture stages 1–12 each checked for responsible layer, inputs/outputs, ownership before/after, preconditions, completion, failure outcomes, retained resources, accounting effects, backpressure and observability.
- Lifecycle/accounting checked for distinct job/ledger/native axes, explicit submission vs completion vs release vs physical destruction, pending-release/quarantine retention, cancellation-request vs completion, partial-transfer failure and shutdown/restart semantics.
- Every provider question Q-01..Q-14 and internal Q-RF question has owner, evidence/constraint, impact, required decision/evidence and OPEN status; no provider answer/agreement fabricated.
- Implementation phases D0/C1/P0/I1/I2/I3/V1/P1 each have dependencies, deliverables and acceptance criteria; all implementation/hardware/production phases explicitly marked proposed/not authorized/NO-GO.
- Proposed architecture/lifecycle/boundary content labeled proposed/not implemented and avoids concrete API/type/signature/ABI definitions; existing facts labeled implemented/current; quoted historical test/evidence counts labeled not re-executed.
- Exact inspected HEADs/pins/native series consistent across docs; Hub records reflect actual campaign/item/issue state.
- No runtime code, tests, public API/ABI, dependency pin/lock, native patch/build, model files or runtime behavior changed: repository diff limited to documentation/roadmap/index files. No local absolute/private paths, credentials or sensitive diagnostics introduced in new mission docs.
- Manual validation remains **NOT TESTED**.

## 9. Commit, push and readback record

- **Pre-mission RAMforge HEAD:** `49b25214df0058e1ce81e680a4f1c01e24190ead` (clean; pin `55166f9`; 13-patch native tree).
- **Primary design commit/push:** `dc84cb1c407ef203de552696f7566408e9e75de2` (`docs(research): design async expert pipeline architecture`), fast-forward `49b25214df0058e1ce81e680a4f1c01e24190ead..dc84cb1c407ef203de552696f7566408e9e75de2`, pushed only to RAMforge `main` via authenticated HTTPS credential helper (SSH key unavailable). No force push, history rewrite, branch deletion, reset/stash/clean, pin change, native patch/build or model operation.
- **Follow-up documentation addendum:** this commands/provider-status record is committed as a documentation-only addendum on `main` fast-forward from `dc84cb1c407ef203de552696f7566408e9e75de2`; final exact HEAD/readback is recorded in issue #15 addendum comment and Project #6 operational journal. Design content/scope/readiness statuses are unchanged.
- **Hub post-push readback:** shared parent and issue #15/#16 Project fields verified; issue #16 exact docs commit/comment posted; Hub README/current-state/journal updated to reflect checkpoint-1 publication, forgeCORE #6 provider workstream observation and pending provider response; implementation verdicts unchanged.
- **Next-action owner:** **forgeCORE engineering conversation** for provider-side architecture/response and explicit acknowledgment; then RAMforge runs Checkpoint 3 convergence and updates unresolved register/Hub. Until then, shared boundary remains unagreed and implementation remains **NO-GO**.

## 10. Remaining limitations

- No forgeCORE provider response yet; Checkpoints 2–4 and shared contract agreement are pending.
- Provider compatibility fixes/patch 0014 are not adopted by RAMforge pin; separate adoption phase/decision required before implementation relies on them.
- Existing provider/consumer deferred items (`D01`–`D11`, `RF-D01`–`RF-D10`, `VG-01`–`VG-04`) remain tracked; none is silently marked fixed.
- No implementation, scheduler, pipeline, overlap, performance, in-flight cancellation, hardware fault-injection/device-loss or production validation was performed; manual validation **NOT TESTED**.
