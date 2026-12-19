# Async Pipeline Readiness Gate

**Reconciled revisions:** RAMforge `061bdf69373f51c9f46f72695ea3ef3fbd62e0bc` (pin `55166f98327187c45be245c7b734e90555ab2192`); forgeCORE public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c` (contract baseline `55166f98...`, native 14 patches / 29 files).  
**Decision basis:** [`RECONCILIATION_REPORT.md`](RECONCILIATION_REPORT.md), [`CONTRACT_RECONCILIATION.md`](CONTRACT_RECONCILIATION.md), [`UNRESOLVED_ISSUES_REGISTER.md`](UNRESOLVED_ISSUES_REGISTER.md), [`ASYNC_TRANSFER_CONTRACT_PROPOSAL.md`](ASYNC_TRANSFER_CONTRACT_PROPOSAL.md).  
**Manual validation:** **NOT TESTED**. This gate authorizes no implementation, pin change, native patch, model operation or hardware claim.

## 1. Separate verdicts

| # | Decision | Verdict | Evidence-backed rationale | What this does not authorize |
|---|---|---|---|---|
| 1 | **Entering a bounded asynchronous architecture design phase** | **GO WITH PREREQUISITES** | Both repositories agree on ownership split; public API/ABI/contract versions are stable and mutually compatible; both legs of stabilization are complete and live Hub items are Done; RAMforge's and forgeCORE's deferred issues are now consolidated with explicit exclusions; a minimum conceptual job/transfer contract can be designed without code changes. | No code/API/ABI/native/pin changes, no implementation, no overlap or production claim. Design phase must first satisfy the prerequisites in §2. |
| 2 | **Beginning implementation of the async transfer contract** | **NO-GO** | No versioned async transfer/job contract exists; provider stabilization fixes at `635cc40` (including native patch 0014) are not in RAMforge's pinned `55166f9`; provider populated-fork/memory-surgery blockers are unresolved; completion-time counters, cancellation, and event/device validation gaps remain; hardware failure-injection evidence absent. | No contract code/API landing, no native patch, no scheduler. |
| 3 | **Beginning pipeline implementation** | **NO-GO** | All #2 blockers apply plus no agreed scheduler/backpressure/overlap protocol, no agreed populated paged-KV/fork scope, no hardware validation of rollback/cancellation/overlap, and RAMforge's staging failure-injection hardware test remains unvalidated. | No runtime pipeline, scheduler, prefetch/overlap, or speculative future-pipeline APIs. |
| 4 | **Enabling SSD → RAM → VRAM overlap on real hardware** | **NO-GO** | No async transfer/job contract, no cancellation/completion semantics beyond synchronous/targeted primitives, no implementation, no overlap measurement protocol or hardware evidence; current pin lacks provider stabilization fixes. | No hardware overlap trials/claims, no performance claim. |
| 5 | **Claiming production readiness** | **NO-GO** | No pipeline implementation/overlap evidence, no production fault-injection/device-loss validation, manual validation NOT TESTED, unresolved blockers and explicit exclusions listed in the register, and RAMforge's pin does not include provider stabilization fixes. | No production readiness, performance, safety-under-all-faults or manual validation claim. |

## 2. Prerequisites and acceptance criteria for the next bounded design phase

The design phase may start as a documentation/architecture-only mission only when all of the following are met or explicitly assigned:

1. **Versioned contract design accepted jointly:** design defines the minimum conceptual contract in [`ASYNC_TRANSFER_CONTRACT_PROPOSAL.md`](ASYNC_TRANSFER_CONTRACT_PROPOSAL.md) covering job identity/generation, source/destination/pinned-staging ownership, submission/completion states, idempotent observation, lease lifetime, cancellation-request vs completion, errors/partial transfers, rollback/retention, host/device accounting states, backpressure, drain/shutdown, device/context loss, diagnostics and versioning. **Acceptance:** contract draft explicitly maps every responsibility to RAMforge, forgeCORE or shared boundary and has no concrete code/API/ABI names unless separately authorized; design review records acceptance by both owning conversations via Hub; all unresolved items have explicit include/exclude decisions.
2. **Pin/adoption plan for provider fixes (`XR-01`, `XR-05`):** separate RAMforge decision plan for whether/how to adopt forgeCORE `635cc40` (14 patches/29 files) and rebuild native verification before implementation, or a documented decision to constrain scope to behavior verified at pin `55166f9`. **Acceptance:** plan names exact revisions, compatibility/migration steps, native verifier/manifest update, test/regression scope and owner; no pin change occurs during design unless separately authorized.
3. **Explicit initial-scope exclusions and guards:** design states that populated model-level GPU paged-KV fork (`D01`/`XR-02`), generic `Context::memory()` mutation while GPU paged-KV active (`D02`), concurrent cross-thread group mutation requiring native single-call atomicity (`D03`), and paged-KV COW byte-rollback semantics (`D08`) are excluded from initial implementation unless resolved; design defines fail-closed guards/constraints. **Acceptance:** scope matrix marks each include/exclude with rationale; no design depends on excluded behavior; any future inclusion has prerequisite resolution.
4. **Accounting semantics locked:** design fixes state/time transition definitions for requested/reserved/submitted/native-in-flight/completed/published/release-pending/released/cancelled/failed-retained for host and device domains; no conflation with provider submission-time counters; RAMforge ledgers remain separate from native facts. **Acceptance:** design review confirms counters/fields will be named/observed by lifecycle state; `D06` dependency/exclusion is explicit.
5. **Drain/device-loss/cancellation policy defined:** design defines single-owner context/thread assumption, bounded drain timeout semantics, fail-closed quarantine/process-restart policy for device/context loss and failed/unproven transfers, and cancellation-request/completion semantics for supported/unsupported operation classes. **Acceptance:** policy section exists with acceptance tests to be implemented in later phases; no in-process recovery or hardware cancellation claim until tested.
6. **Validation evidence plan defined:** design defines separate hardware/CPU/fault-injection/manual validation matrices, including staging post-stage/transfer failure injection (`VG-01`), CUDA native failure/device-loss/quarantine injection (`VG-02`), real-model evidence at the then-current head/pin (`VG-03`) and an overlap/measurement protocol (`VG-04`). **Acceptance:** matrix names fixtures/models, expected classifications, evidence artifacts, non-claims and owners; manual validation remains NOT TESTED until actually executed and recorded.
7. **Hub synchronization:** design mission records exact inspected revisions, contract decisions/handoffs and statuses in Project #6; any forgeCORE documentation changes are handed off, not edited by RAMforge; no duplicate parent/issue. **Acceptance:** live Project statuses and Hub contract register match repository evidence.

## 3. Acceptance gates for later phases

### Gate to begin async transfer contract implementation (currently NO-GO)

Implementation of the new contract cannot start until:

- Design-phase acceptance criteria §2 are complete and recorded.
- A separately authorized RAMforge pin/adoption decision resolves `XR-01`/`XR-05` (or explicitly accepts pinned-provider limitations with a bounded risk decision); no reliance on absent `635cc40` fixes.
- New contract version and responsibility boundary are approved through Hub coordination, with public API/ABI compatibility/migration notes and native patch/series compatibility requirements.
- Excluded blockers (`D01`, `D02`, `D03`, `D08` if applicable) are either resolved or fail-closed excluded in contract/implementation scope; `D06` completion-time counters are fixed or explicitly not relied upon.
- Test plan includes unit/CPU contract tests plus deterministic failure-injection paths for contract state transitions, idempotent observation, rollback/retention, budgets and generation rejection.
- No hardware overlap/production claim is made at this gate.

### Gate to begin pipeline implementation (currently NO-GO)

- Contract implementation gate passed and implemented contract has passing CPU/unit/hardware tests for its defined scope.
- RAMforge and forgeCORE agree on scheduler ownership/backpressure/priority policy boundary, single-owner decode/mutation rules and publication gate.
- Hardware validation of staging/transfer rollback/failure injection (`VG-01`/`VG-02`) exists for the proposed operation classes; no unvalidated fault path is used in overlap.
- Provisional end-to-end job lifecycle tests pass with cancellation-unsupported/request/completion behavior and device/context loss fail-closed handling.
- No populated model fork/generic Memory surgery or concurrent group mutation in scope unless its prerequisites are resolved.

### Gate to enable overlap on real hardware (currently NO-GO)

- Pipeline implementation gate passed.
- Separate overlap measurement protocol (`VG-04`) defined and executed with exact device/model/fixture/settings, targeted timing records and memory peaks; results reported as raw measurements unless statistically justified.
- Fault-injection/device-loss/cancellation behavior validated for enabled scope; no hidden global synchronization/unsafe reuse; failure paths verified to retain/quarantine resources and budgets fail-closed.
- Both owning conversations review evidence; manual validation executed/recorded separately or explicitly remains NOT TESTED; only then may an overlap claim be made.

### Gate to claim production readiness (currently NO-GO)

- All above gates passed on supported scope/hardware/revisions.
- Hardware fault injection/device-loss/recovery limitations explicitly documented and accepted; soak/endurance evidence, bounded history/tombstones (`D11`), provider/consumer P2 hardening relevant to long-running operation and manual validation are complete; pin/native manifest verified; no unresolved P1/blocker items in register.
- Production-readiness claim limited to exact validated models/dtypes/architectures/devices/contexts; unsupported scope listed explicitly.

## 4. Explicit non-goals and unresolved-issue treatment

- **Explicit initial exclusions (must be guarded/documented):** populated model-level GPU paged-KV fork (`D01`/`XR-02`), generic `Context::memory()` mutation during GPU paged-KV (`D02`), concurrent/multi-thread group binding without native atomicity (`D03`), paged-KV COW byte-level spare rollback assumption (`D08`), provider completion-time counter reliance (`D06`) until fixed, multi-device/multi-context/multi-thread pipeline, raw-FFI consumer paths (`D04`, `D07`), MTP/dense/shared fallback coverage, non-validated dtypes/architectures, in-process device reset/recovery and hardware in-flight cancellation.
- **Deferred but not forgotten (register):** RAMforge `RF-D01`..`RF-D10`, provider `D04`–`D11`, validation gaps `VG-01`..`VG-04`; none is silently marked implemented.
- **No implementation or claim authorized by this gate:** a successful reconciliation does not authorize code, API/ABI, dependency pin, native patch, model file or runtime behavior changes.
