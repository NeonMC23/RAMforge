# Design Evidence Index — RAMforge Async Pipeline Architecture

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream  
**Status:** **ARCHITECTURE DESIGN EVIDENCE — NOT IMPLEMENTATION**  
**Inspected revisions:** RAMforge `main` `49b25214df0058e1ce81e680a4f1c01e24190ead` (pin `55166f98327187c45be245c7b734e90555ab2192`); forgeCORE public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c` (read-only; code/contract baseline `55166f98327187c45be245c7b734e90555ab2192`); upstream native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; RAMforge native tree 13 patches / 29 files; forgeCORE public main 14 patches / 29 files including additive patch `0014`.  
**Manual validation:** **NOT TESTED**. No code/build/test/native verifier/model/hardware execution was performed in this mission.

**Evidence classes used below:**
- **Directly inspected (design mission):** repository docs/source/config/Hub read during this mission; no tests executed.
- **Directly observed live GitHub/Hub:** API reads/readbacks during this mission.
- **Quoted historical evidence (not re-executed):** results recorded in committed reports at a stated revision, cited for traceability only.
- **Proposed:** architecture/lifecycle/boundary/phase statements in this directory; not implemented behavior and not agreed with forgeCORE.

Local absolute paths, private machine locations, credentials and sensitive diagnostics are intentionally omitted. Public repo-relative paths, commit IDs, issue/Project IDs and sanitized observations are used.

## 1. Inspected repository and Hub state

| Observation | Evidence | Class |
|---|---|---|
| RAMforge branch/HEAD/worktree/remotes/tags | `git status --short --branch` = `main...origin/main` clean; `git rev-parse HEAD` = `49b25214df0058e1ce81e680a4f1c01e24190ead`; `git remote -v` origin `https://github.com/NeonMC23/RAMforge` (SSH/HTTPS transport details omitted); only `main`; tags `alpha-0.1.0`, `alpha-0.6.3`; recent commit is docs reconciliation `49b2521`. | Directly inspected |
| RAMforge public `main` | GitHub API `repos/NeonMC23/RAMforge/commits/main` = `49b25214df0058e1ce81e680a4f1c01e24190ead` (`docs(research): reconcile cross-repository async readiness`). | Directly observed live GitHub |
| RAMforge forgeCORE pin | `Cargo.toml:12` declares Git `forge-core` rev `55166f98327187c45be245c7b734e90555ab2192`; `Cargo.lock` resolves forgeCORE packages from same source; `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs:10` `EXPECTED_FORGECORE_REV` same full hash; no path override; dependency direction safe API only. | Directly inspected |
| RAMforge native verifier | `scripts/verify-native-r124.sh` expects 13-patch/29-file pinned series, patch `0013` checksum, reference CUDA artifact SHA `3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071`; no verifier change made. | Directly inspected; historical verifier pass quoted in reconciliation, not re-run |
| forgeCORE public `main` | GitHub API `repos/NeonMC23/forgeCORE/commits/main` = `635cc40de1f7661694439f9933b3e6122aa7c35c` (`docs: publish engineering stabilization audit, remediation, readiness and evidence`); recent commit list `635cc40`, `eddaba5`, `7e9de2b`, `9a0ec47`, `6265757`, `5bc71f2`, `c1152ba`, `f4dc835`, `6bf5e93`, `55166f9`, `115aac5`, `1be6327`; no later public commit observed at refresh. | Directly observed live GitHub |
| forgeCORE read-only tree | Public tree at `635cc40` inspected read-only in existing clean detached campaign worktree; no forgeCORE file modified. Public `635cc40` is authoritative; original/local branch state not modified. | Directly inspected (read-only) |
| Provider diff above pin | `git diff --name-only 55166f9..635cc40` includes provider core source files `context.rs`, `context/{gpu_paged_kv,paged_kv}.rs`, `gpu.rs`, `gpu/{expert,expert_demand,paged_kv}.rs`, `native_streaming.rs`; `forge-staging` Rust/native runtime/staging files; focused tests; docs/evidence; `patches/0014-paged-kv-metadata-stream-ordering.patch`; `patches/native-manifest.json`. | Directly inspected diff metadata |
| Hub Project #6 before mission | `gh api graphql` ProjectV2 readme and item list: Project title `Forge Ecosystem — Engineering Hub`; README snapshot `2026-12-19T15:53Z` from prior reconciliation; 56 items; prior stabilization parent/subitems and #14 Done; existing general proposed item `PVTI_lAHOBCifs84BwXpczhS33O4` (`Asynchronous Execution and Overlap (PROPOSED — not scheduled)`, Backlog/Shared); no `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` campaign item yet. | Directly observed live Hub |
| Prior reconciliation issue #14 | RAMforge issue #14 state `closed`, reason `completed`, closed `2026-12-19T15:55:45Z`; docs commit `49b2521`; prior deliverables present under `docs/research/CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/`. | Directly observed live GitHub |
| Existing forgeCORE coordination handoff #10 | RAMforge issue #10 OPEN, 8 comments, Project item `PVTI_lAHOBCifs84BwXpczhS6AXg` Deferred; historical callback/async handoff; not modified by forgeCORE; remains existing context. | Directly observed live GitHub |
| Mission tracking / shared parent created | RAMforge issue #15 `https://github.com/NeonMC23/RAMforge/issues/15`, Project item `PVTI_lAHOBCifs84BwXpczhTEUVs` In Progress/Owner RAMforge/Repo Scope RAMforge/Architecture/High/Architecture/Milestone `ASYNC-PIPELINE-ARCHITECTURE-DESIGN`; shared campaign parent DraftIssue Project item `PVTI_lAHOBCifs84BwXpczhTEUfs` In Progress/Owner Shared/Repo Scope Cross-repository/Architecture/High/Architecture; start comment https://github.com/NeonMC23/RAMforge/issues/15#issuecomment-7872913659. Hub README updated at start (`2026-12-19T18:59:42Z`). | Directly observed live Hub after creation/update |

## 2. Reconciliation and stabilization evidence read (complete/required context)

| Document / location | Content used | Class |
|---|---|---|
| `docs/research/CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/RECONCILIATION_REPORT.md` | Exact inspected state; snapshot discrepancy `1bb3cfe` vs `061bdf6`; `XR-01`..`XR-06`; Hub discrepancy resolution; no implementation scope. | Directly inspected |
| `.../CONTRACT_RECONCILIATION.md` | Areas A–H: ownership/identity, leases/synchronization, transfer/completion, failure/rollback, accounting, paged-KV/COW, shutdown/recovery, compatibility/versioning. | Directly inspected |
| `.../UNRESOLVED_ISSUES_REGISTER.md` | `XR-01`/`XR-02`/`XR-03`/`XR-04`/`XR-05`; provider `FC-STAB-D01`..`D11`; RAMforge `RF-D01`..`RF-D10`; validation gaps `VG-01`..`VG-04`; owners/severity/acceptance. | Directly inspected |
| `.../ASYNC_TRANSFER_CONTRACT_PROPOSAL.md` | Minimum conceptual async job contract, ownership split, lifecycle/cancellation/accounting/backpressure/drain/device-loss/versioning proposals. | Directly inspected |
| `.../READINESS_GATE.md` | Five readiness verdicts and design/later gates/acceptance criteria; initial-scope exclusions. | Directly inspected |
| `.../EVIDENCE_INDEX.md` | Evidence classification/sources/limitations; prior quoted validation counts. | Directly inspected |
| `.../results/RECONCILIATION_RESULTS.md` | Deliverables, verdicts, validation and non-claims. | Directly inspected |
| `docs/research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/ASYNC_PIPELINE_READINESS.md` | RAMforge stabilization-campaign capability inventory, prerequisites, non-claims; provider fixes absent from pin. | Directly inspected |
| `.../ENGINEERING_STABILIZATION_AUDIT.md`, `ENGINEERING_STABILIZATION_REMEDIATION.md` | `F-001`..`F-022` findings/status, source fixes and deferred P2/P3 list; validation counts quoted historically, not re-run. | Directly inspected (committed evidence not re-executed) |
| `.../CROSS_REPOSITORY_CONTRACT_MATRIX.md` | RAMforge/provider contract surface matrix and pinned native assumptions. | Directly inspected |
| `docs/README.md`, `docs/FORGECORE_INTEGRATION.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md` | Current documentation index, dependency pin/safe API boundary, native prerequisite, current roadmap and planned/proposed directions. | Directly inspected |

## 3. RAMforge architecture/runtime source inspected

| Source | Architectural facts used | Class |
|---|---|---|
| `crates/ramforge-runtime/src/host_staging.rs` | Bounded pinned pool `PinnedPool` acquire/release/clear/stats; direct/copy modes, tensor/coalesced read grouping, `HostReadJob` prepare/finish, outstanding-byte/concurrency limits, cleanup/fail-closed capacity fallback. | Directly inspected |
| `crates/ramforge-runtime/src/inference_service.rs` | `prepare_staged_pipeline` plans active+pending+pool budget, stages pending layers and submits H2D batch before returning; `commit_staged_pipeline` waits/validates and invalidates graph/commits; `abort_staged_pipeline` waits/discards; `replace_staged_layers` single-context invalidation/evict/stage/rollback; `fail_pipeline_commit`/`discard_pending_after_failure` fail-closed cleanup; service state/unload. | Directly inspected |
| `crates/ramforge-runtime/src/staging_plan.rs` | Staging plan schema, layer/candidate selection, budget/active/pending/pool fields and explicit transfer/compute overlap support flag; pure planning not scheduler. | Directly inspected |
| `crates/ramforge-runtime/src/expert_cache.rs` | Expert catalog/cache windows, pins/refs, async prefetch submission/results, budget snapshot, window begin/complete/cancel, prefetch candidate/policy and bounded stats; existing host policy authority. | Directly inspected |
| `crates/ramforge-runtime/src/weight_streaming.rs` | SSD→managed host RAM weight streaming manager, staging/eviction/pin lifecycle, budget charges/release, explicit no-controlled-SSD→VRAM-streaming boundary. | Directly inspected |
| `crates/ramforge-runtime/src/async_streaming.rs` | Bounded fixed worker pool/priority queue, coalescing, demand upgrades/supersede/cancel, worker staging allocation/charges, shutdown/drain and stats; host-side only. | Directly inspected |
| `crates/ramforge-runtime/src/device_budget.rs` | `DeviceMemoryBudget` reserved/committed/pending-release states and audited transitions; pending release charged until finalized; bounded ledger snapshot/accounting verification. | Directly inspected |
| `crates/ramforge-runtime/src/shared_budget.rs`, `crates/ramforge-core/src/memory.rs`, `crates/ramforge-core/src/datasource.rs` (source review prior reconciliation) | Host logical budget shared across staging/expert/KV; allocation/reservation/release; datasource read safety/deferred gaps recorded in reconciliation (`RF-D03`). | Directly inspected (current); datasource gap cited from reconciliation/audit |
| `crates/ramforge-runtime/src/cuda_dynamic_expert.rs` | Callback-scoped synchronous bridge; host/device budgets; per-resource ID/generation; allocate/upload/register/bind; deferred release completion polling; pending cleanup; fail-closed Drop; bounded window history; fallback observations; no async job scheduler. | Directly inspected |
| `crates/ramforge-runtime/src/cuda_external_experts.rs` | Quiescent-boundary external expert manager: device budget reservation, owner buffers/metadata, bind/replace/unbind, overwrite quiescence check, deferred release completion, cleanup/diagnostics. | Directly inspected |
| `crates/ramforge-runtime/src/cuda_paged_kv.rs`, `paged_kv.rs`, `native_kv_state.rs` | Manager policy/ledger/reservations/reuse/shared ownership/pending release/copy/fork/COW boundaries; populated model fork workaround via `Memory::copy_seq`; excluded from initial async scope. Detailed deferred P2 items from reconciliation. | Directly inspected (targeted) |
| `crates/ramforge-runtime/src/forgecore.rs` | Safe adapter forwarding only; no direct forge-sys/native FFI; copy/paged/callback methods are adapter wrappers. | Directly inspected |
| `crates/ramforge-runtime/src/gpu_operational.rs` | Operational state model/transitions, readiness/capability inspection, cleanup/shutdown orchestration, fail-closed retention, explicit no native reset/recovery claim. | Directly inspected |
| `crates/ramforge-runtime/src/gpu_admission.rs` | Typed admission/preflight and rejection codes, separate device budget/reusable/pending-release checks; planning gate, native manager authoritative. | Directly inspected |
| `crates/ramforge-runtime/src/runtime_intel/supervisor.rs` | Supervisor states/transitions, durable bounded journal, single-writer lock, snapshot/checksum/recovery classification, drain/shutdown and no unknown-outcome replay. | Directly inspected |
| `Cargo.toml`, `Cargo.lock`, `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`, `scripts/verify-native-r124.sh` | Exact dependency pin, disabled override rules, safe dependency direction, native verifier 13-patch expectations/reference hash. | Directly inspected |

## 4. forgeCORE public provider evidence inspected (read-only `635cc40`)

| Source | Architecture fact / boundary used | Class |
|---|---|---|
| `docs/ASYNC_PIPELINE_READINESS.md` | Provider verdict Go with prerequisites for design / No-Go implementation today; reliable primitives, blockers (`D01`–`D03`, completion-time counters, event validation, bounded history), missing async guarantees. | Directly inspected |
| `docs/ENGINEERING_STABILIZATION_AUDIT.md`, `docs/ENGINEERING_STABILIZATION_REMEDIATION.md` | P0/P1 fix commits and deferred findings `FC-STAB-D01`..`D11`; validation evidence classification; no hardware fault injection/device-loss. | Directly inspected |
| `docs/adr/0001-engineering-stabilization-async-readiness.md` | Accepted provider-boundary decision: stabilization fixes do not change public API/ABI/contract versions, no async pipeline implementation, future async pipeline needs separate versioned contracts/preconditions. | Directly inspected |
| `docs/CROSS_REPOSITORY_CONTRACT_MATRIX.md`, `docs/API_COMPATIBILITY.md`, `docs/PROJECT_STATE.md`, `docs/README.md` | Public contract/code baseline `55166f9`, stabilization docs/code at `635cc40`; public API/contract compatibility policy; provider deferred items; historical consumer snapshot. | Directly inspected |
| `docs/CUDA_EXPERT_DEMAND_STREAMING.md`, `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md` | Callback-scoped synchronous CUDA demand upload with temporary pinned staging + single transfer wait; bind/release/rollback/sole-context gate; fallback observations; CPU/host/paged ownership split; current contract versions. | Directly inspected |
| `docs/R13_CUDA_ASYNC_EXECUTION.md`, `docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md` | R13 operation/tensor completion leases/retention/targeted fences/timeout/cancel-unsupported; R14 exact-generation release completion and D2D copy/fork/COW; pending copy/failure limits. | Directly inspected |
| `docs/R15_NATIVE_OPERATION_SAFETY.md`, `docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md` | Native safety failures/quarantine, process-wide latch/no reset, resource retention until process exit, fatal CUDA boundary, no hardware fault injection/device-loss. | Directly inspected |
| `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`, `docs/PAGED_KV.md`, `docs/NATIVE_BACKEND_MAINTENANCE.md`, `docs/NATIVE.md` | Paged-KV scope/blockers, metadata stream ordering patch 0014, native pin/patch management. | Directly inspected |
| `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` | R16/R17 future overlap/multi-tier/cross-resource workstreams; not started, separate from current design; policy remains RAMforge-owned. | Directly inspected |
| `crates/forge-core/src/native_streaming.rs`, `gpu.rs`, `gpu/async_exec.rs`, `gpu/expert.rs`, `gpu/expert_demand.rs`, `gpu/paged_kv.rs`, `memory.rs`, `context.rs`, `context/gpu_paged_kv.rs`, `context/paged_kv.rs`, `crates/forge-staging/src/lib.rs`, native runtime/staging files | Exact resource/id/generation/lease/binding/release tracker/observation semantics; async operation states/retention/wait/cancel-unsupported; callback upload synchronous behavior; paged-KV mirror/mutation blocker; failure/quarantine and transfer/event primitives. | Directly inspected (targeted source) |
| `patches/0014-paged-kv-metadata-stream-ordering.patch`, `patches/native-manifest.json` | Additive native patch 0014; manifest 14 patches/29 files at provider main. | Directly inspected |

## 5. Quoted historical evidence (not executed in this mission)

- **RAMforge stabilization campaign at `061bdf6`** (from `docs/research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/results/`): workspace **1273 passed / 0 failed / 138 ignored** across 45 summaries; check/Clippy exit 0 with pre-existing warnings; pinned 13-patch native verifier pass; fixture RTX dynamic/external/CPU tests passed; staging post-stage failure validation remained unvalidated with available fixture; real DeepSeek test skipped without model env. These are historical quoted results, not rerun here.
- **RAMforge real DeepSeek Q4_K_M partial-offload validation at `1bb3cfe`** (from `docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/`): historical callback partial-offload parity/fallback/cleanup evidence; not re-run at `061bdf6` or `49b2521`.
- **forgeCORE stabilization campaign at `635cc40`** (from provider `docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/README.md`): strict fmt/Clippy; native 14/29 replay; workspace CPU 544 passed/0 failed/78 ignored; RTX 3050 staging/foundation/async/expert/paged-KV suites reported; no hardware fault injection/device-loss/live cancellation; manual NOT TESTED. Quoted, not rerun here.
- **Current design mission:** no `cargo test`, `cargo check`, build, native verifier, model load, CUDA/hardware test, calibration or manual validation was executed. Only filesystem/git/API/documentation/static source inspection and Markdown link/content validation were performed.

## 6. Gaps and limitations

1. Provider public `635cc40` code/docs were inspected read-only; no provider build/test was executed and the fixes/patch 0014 are not present in RAMforge's pinned tree `55166f9`.
2. The proposed architecture/lifecycle/contract are conceptual and **not agreed** with forgeCORE; Q-01..Q-14 remain OPEN pending provider response and Checkpoint 3 classification.
3. No hardware fault injection, device-loss/reset, live in-flight cancellation, populated model paged-KV fork support, generic Memory-surgery safety, paged-KV COW byte rollback, multi-context/thread mutation or overlap/performance evidence exists; manual validation **NOT TESTED**.
4. Existing historical hardware/CPU results are evidence at their recorded revisions only; they do not establish the proposed async pipeline.
5. Provider stabilization fixes at `635cc40` are necessary baseline considerations but do not themselves implement the future async job contract or resolve all deferred provider/consumer items.
6. Local historical forgeCORE checkouts/worktrees were not modified or used as authoritative; public `635cc40` and RAMforge `49b2521` are the inspected published references.
