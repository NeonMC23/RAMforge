# Implementation Phase Plan — Future Async SSD → RAM → VRAM Expert Pipeline

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream  
**Status:** **PROPOSAL ONLY — NOT IMPLEMENTATION AUTHORIZATION**  
**Observed state:** RAMforge `49b25214df0058e1ce81e680a4f1c01e24190ead`; pin `55166f98327187c45be245c7b734e90555ab2192`; forgeCORE public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c` (read-only); native upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; pinned native 13 patches / 29 files vs provider main 14 patches / 29 files.  
**Manual validation:** **NOT TESTED**.

**Authorization rule:** This plan describes future phase boundaries, dependencies, acceptance criteria and gates. None of the phases below is authorized by this design campaign. Each implementation/validation phase requires a separate explicit mission decision, Hub coordination record and readiness-gate review. The current readiness verdicts remain: bounded design **GO WITH PREREQUISITES**; contract implementation, pipeline implementation, hardware overlap and production readiness **NO-GO**. Completing this design mission does not change those verdicts.

## 1. Phase overview

| Phase | Objective | Owner | Current status | Depends on |
|---|---|---|---|---|
| **D0** | Bounded architecture design, boundary questions and Hub handoff (this campaign) | RAMforge workstream + separate forgeCORE response | In progress during campaign; RAMforge deliverables published, provider response pending | Mission authorization/readiness prerequisites |
| **C1** | Provider response and shared contract convergence (Checkpoints 2–4) | RAMforge + forgeCORE conversations via Hub | **NOT STARTED** — awaits forgeCORE response | D0 Checkpoint 1 handoff |
| **P0** | Provider baseline adoption decision/phase (`635cc40` or verified equivalent + native rebuild) | RAMforge (separate authorized pin/adoption mission); forgeCORE maintains provider | **PROPOSED / NOT AUTHORIZED** | D0/C1 coordination; separate RAMforge authorization |
| **I1** | Shared async transfer contract implementation + RAMforge adapter integration (no scheduler/pipeline) | forgeCORE provider contract owner + RAMforge consumer integration | **NO-GO / NOT AUTHORIZED** | C1 shared contract acceptance; P0 if relying on corrected baseline |
| **I2** | RAMforge job manager, admission, budgets, backpressure, coalescing/cancellation policy | RAMforge | **NO-GO / NOT AUTHORIZED** | I1 accepted/validated; D0 design acceptance; deferred P2 fixes as scoped |
| **I3** | Pipeline integration with expert cache, binding/publication, model lifecycle and supervisor | RAMforge (with provider contract support as agreed) | **NO-GO / NOT AUTHORIZED** | I2 accepted/validated; failure-injection/lifecycle prerequisites |
| **V1** | Real-hardware overlap enablement and measurement validation | RAMforge (hardware owner) + forgeCORE if provider changes required | **NO-GO / NOT AUTHORIZED** | I3 accepted/validated; P0 baseline; defined overlap protocol |
| **P1** | Production-readiness gate, endurance/soak and manual validation | RAMforge + forgeCORE as relevant | **NO-GO / NOT AUTHORIZED** | V1 + all prior gates; unresolved blockers closed/excluded/accepted |

## 2. Phase D0 — Bounded architecture design (current mission)

**Scope:** documentation/architecture and Hub coordination only; no code, API/ABI, tests, pin, native patch/build, model, runtime behavior or hardware work.

**Dependencies:** readiness gate design verdict; refreshed exact repository/Hub state; access to reconciliation evidence and coordination protocol.

**Deliverables:**
- eight documents in `docs/research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/` (architecture, lifecycle, boundary, compatibility, questions, phase plan, evidence index, results);
- RAMforge documentation index/roadmap references as necessary;
- Hub tracking issue/shared parent, checkpoint-1 handoff issue to forgeCORE, updated Hub README/register/journal and accurate agreed/unresolved status.

**Acceptance criteria:**
1. End-to-end 12 stages define responsible layer, inputs/outputs, ownership, preconditions, completion, failures, retained resources, accounting, backpressure and observability.
2. Admission/budgets, scheduling/backpressure, SSD→RAM staging, RAM→VRAM policy and runtime integration are covered; existing vs proposed behaviors are explicitly labeled.
3. Minimum 14 provider boundary questions have owners, evidence, impact, required decision and OPEN/unresolved status; no provider answer invented.
4. Provider compatibility recommendation explicitly keeps pin for design and proposes separate adoption phase before implementation; no pin/native change.
5. Validation confirms Markdown links/cross-references, ownership, proposed-vs-implemented labels, lifecycle/accounting consistency, phase acceptance criteria, no accidental API/ABI contract, exact HEAD/pin values, Hub truth. Manual validation NOT TESTED.

**Gate outcome:** At most allows Checkpoint 1 handoff and continued architecture discussion; does **not** authorize C1 conclusions without provider response, P0 adoption, I1/I2/I3/V1/P1 implementation or hardware overlap.

## 3. Phase C1 — Provider response and shared contract convergence (Checkpoints 2–4)

**Scope:** compare RAMforge and forgeCORE architecture proposals; reconcile shared boundary; document agreement/conditions/conflicts/out-of-scope items. Documentation/coordination only unless separately authorized.

**Dependencies:** D0 checkpoint-1 handoff; forgeCORE provider-side architecture/design response through Hub; both owners available for explicit acknowledgment.

**Deliverables:**
- provider response record / comments linked through Hub;
- convergence matrix for all Q-01..Q-14 and shared boundary elements using only `AGREED`, `AGREED WITH CONDITIONS`, `UNRESOLVED`, `CONFLICT`, `OUT OF SCOPE` with evidence/decision owner;
- final shared boundary/contract concept (no implementation), versioning/compatibility plan and agreed initial scope/exclusions;
- updated unresolved register and RAMforge architecture documents as needed.

**Acceptance criteria:**
1. ForgeCORE explicitly answers Q-01..Q-14 or records why unresolved; RAMforge does not fill in provider answers.
2. Every shared boundary row has classification, evidence, decision owner and, for CONFLICT/UNRESOLVED, both positions and missing evidence.
3. Agreement is explicit from both owners through Hub/their owning records; no shared contract is marked agreed from publication alone.
4. Versioning/contract evolution and native manifest dependency are agreed; initial exclusions/conditions are explicitly acknowledged or remain unresolved with NO-GO.
5. No implementation code/API/ABI/pin/native/model changes occur in this convergence phase unless separately authorized.

**Gate outcome:** Enables writing a separately authorized implementation proposal only when all blocking rows are AGREED/AGREED WITH CONDITIONS/OUT OF SCOPE with explicit owner sign-off and no silently ignored conflicts. Unresolved/conflict rows keep implementation NO-GO for affected scope.

## 4. Phase P0 — Separate provider baseline adoption decision and phase (proposed)

**Scope:** separately authorized RAMforge decision/phase to adopt forgeCORE public `635cc40` or independently verified equivalent with native rebuild/verifier alignment and compatibility/regression evidence. Provider fixes/native patch 0014 are not in current pin `55166f9`. This phase is not required to keep designing concepts, but is a prerequisite before implementation relies on provider stabilization/corrected native behavior.

**Dependencies:** separate owner authorization; C1 coordination on target baseline and native manifest; availability of build/test toolchain/hardware if regression evidence requires; no concurrent uncoordinated pin changes.

**Deliverables/evidence:**
- explicit pin/adoption decision record with target forgeCORE full commit and unchanged/ changed contract analysis;
- independent API/ABI/contract-version diff review and provider compatibility note (public API/C layout/contract versions);
- fresh native tree built from upstream `v0.5.0` + chosen manifest (14 patches / 29 files for `635cc40`), manifest/hash/apply/series verification and CPU/CUDA builds;
- updated RAMforge native verifier/reference artifact expectations and dependency pin/lock/contract test (only when authorized);
- CPU/workspace/focused plus available RTX fixture/model regression evidence, including staged/abort/failure paths, callback CUDA demand/fallback, external expert release, async/deferred-release/paged-KV and supervisor/journal regressions; explicit failure-injection limitations;
- Hub updated with exact commits, pin, native series, validation classification and remaining limitations.

**Acceptance criteria:**
1. Chosen provider revision/native manifest is explicit; no mixed 13-patch verifier with 14-patch tree.
2. Compile/API/ABI compatibility verified; existing safe boundary/no direct FFI preserved.
3. Native verification and CPU/hardware regression evidence recorded at the new revision with exact commands/limitations; no claimed tests beyond executed.
4. If adoption is declined, decision documents that implementation relying on corrected behavior remains blocked or explicitly accepted risk/limitations; no false claim of fixes on old pin.
5. No implementation of async contract/pipeline is included in P0 unless a separate authorization explicitly covers it (default: not covered).

**Gate outcome:** Establishes a verified provider/native baseline for later implementation. Does not itself implement the async contract or authorize pipeline overlap.

## 5. Phase I1 — Async transfer contract implementation and RAMforge adapter integration (proposed; currently NO-GO)

**Scope:** implement the jointly agreed versioned async transfer-job/host-staged transfer contract at provider and RAMforge consumer boundary only; no scheduler, no pipeline overlap, no speculative prefetch policy, no production claim. This phase requires provider contract implementation (forgeCORE-owned, separately authorized) plus RAMforge consumer adapter tests. If provider contract is not implemented/validated, RAMforge I1 cannot start.

**Dependencies:** C1 shared contract agreement/freeze; P0 provider baseline decision; explicit separate authorization; provider contract implementation and contract evidence; initial scope exclusions/guards approved (`D01`/`D02`/`D03`/`D08` excluded unless resolved); completion-time accounting facts agreed; cancellation semantics agreed (initial scope assumes in-flight CUDA unsupported).

**Deliverables:**
- provider contract implementation + CPU/contract/failure-injection/hardware evidence per agreed scope (owned by forgeCORE, not RAMforge edits);
- RAMforge safe adapter integration (policy-neutral) with typed error mapping, identity/generation association, completion observation, retention/release wiring and fail-closed handling;
- version compatibility check/fail-closed behavior; no direct native FFI/path dependency;
- tests covering ownership/retention across pending/completed/failed/cancel-unsupported states, stale generation rejection, repeated observation idempotence, no double release, partial-transfer failure retention, unsupported version refusal.

**Acceptance criteria:**
1. Contract version is explicit; RAMforge verifies supported version and refuses unsupported combinations.
2. Submission/completion/publication/release distinction is observable and tested; timeout stays pending; unsupported cancellation never frees/reuses.
3. Exact resource/binding generation association is enforced; stale/mismatched observations rejected.
4. Failed/post-submission uncertainty retains resource ownership and charges fail closed; no hidden cleanup or fake success.
5. Host source staging lifetime and destination ownership are guaranteed by the agreed contract; no callback-only borrowed-lifetime assumption.
6. Provider failure/safety/quarantine facts surface through typed mapping; no in-process recovery claim.
7. CPU/contract tests plus available provider/native validation pass with recorded limitations; no overlap/performance claim from I1.
8. No pipeline scheduler, prefetch engine, speculative interface or overlap behavior is included.

**Gate outcome:** Contract implementation accepted/validated for its agreed scope. Still NO authority for pipeline integration or hardware overlap until I2/I3/V1 gates pass.

## 6. Phase I2 — Job manager, admission, budgets, backpressure and scheduling policy (proposed; currently NO-GO)

**Scope:** RAMforge-owned policy/orchestration layer over I1 contract: demand normalization/coalescing, bounded queue/admission, host/device budget reservation/commit/pending-release/quarantine accounting, priority/aging, backpressure, cancellation/supersession requests, eviction candidate selection, diagnostics/history. No pipeline execution integration/overlap claim yet.

**Dependencies:** I1 accepted/validated; D0 policy choices confirmed (Q-RF-01..06); deferred RAMforge P2 items relevant to scope fixed or explicitly bounded (`RF-D01` prefetch mutation, `RF-D02` staging checked arithmetic/limit, `RF-D03` source safety as applicable, `RF-D04` timing race only if timing used for scheduling/diagnostics, `RF-D06` paged-KV excluded if out of scope); no excluded paged-KV/fork path exposed.

**Deliverables:**
- RAMforge policy/job manager implementation with bounded queue/history, separate host/device ledgers and reservation-before-allocation checks;
- demand/coalescing/priority/aging/backpressure state machine and counters; explicit policy reasons for reject/defer/coalesce/cancel/supersede;
- typed error/retained-quarantine accounting; release pending/finalized paths; no hidden reuse;
- policy/unit/contract/failure-injection tests, budget arithmetic/invariants, queue/bounds/backpressure, duplicate coalescing, starvation/aging, stale generation, cancellation-unsupported retention, shutdown/drain policy unit cases.

**Acceptance criteria:**
1. Host/device ledgers remain separate and every state transition matches the agreed accounting model; pending-release/quarantine remain charged/excluded from available.
2. Bounded queues/bytes/in-flight limits enforced; no unbounded growth; demand priority/aging prevents starvation; speculative hints cannot override demand/admission.
3. Coalescing only on compatible same model/context/resource generation; stale/conflicting generation cannot join/complete incorrectly.
4. Backpressure and failure matrix behaves as specified for host/device limits, in-flight, source unavailable, destination unavailable, cancellation pending, delayed completion and unreleasable resources.
5. Pre-submission failures release cleanly; post-submission failures retain/quarantine; retries use new identity; no hidden fallback.
6. Timing/diagnostic counters truthful and bounded; no overlap/performance claim.
7. Tests include CPU/contract/deterministic failure injection and record gaps; manual validation NOT TESTED.

**Gate outcome:** Policy/job manager accepted in isolation. Pipeline integration still requires I3.

## 7. Phase I3 — Pipeline integration with cache, binding/publication and runtime lifecycle (proposed; currently NO-GO)

**Scope:** integrate job manager and agreed transfer contract with existing expert cache/host staging, expert binding/publication and generation tracking, inference-demand hooks, model lifecycle/unload, runtime supervisor/journal, GPU operational state and drain/shutdown. Initial scope remains single-owner/context, demand-driven baseline (bounded hints only if separately accepted), explicit exclusions enforced.

**Dependencies:** I2 accepted/validated; I1 provider contract validated; D0/C1 integration boundaries/roles agreed; P0 baseline adopted/verified if relying on corrected cleanup/teardown/stream ordering; failure-injection validation plan defined (`VG-01`/`VG-02`); excluded paths env/feature gate or compile/runtime guard absent.

**Deliverables:**
- end-to-end integration from demand/read/validation/admission/transfer/completion/publication/consumption/release to supervisor drain/unload with single-owner execution;
- lifecycle guards for model/context unload, failed cleanup, service failed/degraded, drain timeout, shutdown; retained/quarantine diagnostics;
- single-owner publication gate after completion proof+validation; no speculative publication; fallback behavior explicit and honest;
- deterministic failure-injection tests/hardware validation where available for staging/transfer/commit/publication failure, drain/shutdown, stale generations, retention/budget residue, including provider-fix-relevant paths (context teardown failure, staging async failure retention, runtime keepalive/free error, deferred release) to extent feasible;
- exclusion guard tests ensuring initial pipeline cannot reach populated fork/generic Memory D02/concurrent group mutation/paged-KV COW dependency.

**Acceptance criteria:**
1. Stage ownership/lifecycle end-to-end matches architecture; no stage permits publication/consumption before completion proof and validation; publication only at single-owner safe boundary.
2. Existing expert cache/budget ownership is reused without double charge/bypassing pins; existing cache invariants preserved; deferred gaps addressed or path excluded.
3. Model unload/context teardown/drain/shutdown never frees unresolved resources; failures retain/quarantine and surface explicit restart/next action; supervisor single-writer/journal invariants preserved; unknown jobs not replayed.
4. Failure injection demonstrates no leaked buffers/charges/native refs under deterministic cases; hardware staging/transfer/rollback failure tests recorded (`VG-01`/`VG-02`) or explicit remaining validation gap keeps hardware-overlap/production gate NO-GO.
5. Excluded features fail closed/are unreachable in initial pipeline; no generic Memory surgery/populated fork/concurrent group mutation/paged-KV COW reliance.
6. End-to-end functional parity evidence on supported fixture/model scope (CPU and available RTX) without claiming overlap/performance; all claims classified by evidence type.
7. Manual validation NOT TESTED unless separately executed/recorded.

**Gate outcome:** Pipeline functional/lifecycle scope accepted with no overlap claim yet. Enables planning V1 hardware overlap enablement only if failure/rollback prerequisites pass.

## 8. Phase V1 — Real-hardware overlap enablement and measurement validation (proposed; currently NO-GO)

**Scope:** enable and validate real SSD→RAM→VRAM transfer overlap with compute on supported hardware/model scope after I3 acceptance; define and execute measurable overlap protocol, targeted event/fence evidence, memory/accounting peaks, failure injection/cancellation/device-loss limits, no production claim yet.

**Dependencies:** I3 accepted; P0 verified baseline; overlap measurement protocol separately defined and approved (`VG-04`); hardware/RTX environment available with exact model/fixture/settings/dtype/context; failure-injection/device-loss/cancellation validation plan (`VG-02`); no unresolved high-severity safety blockers in enabled scope; explicit separate authorization.

**Deliverables:**
- separate overlap measurement protocol and execution evidence (event/fence ordering, targeted waits, transfer/compute timelines, host/device memory peaks, raw measurements, reproducibility metadata);
- controlled overlap enablement flags/scoping in runtime if authorized (not part of design mission) with fallback/disable path;
- hardware failure-injection/device-loss tests where possible via safe/harness mechanisms, with explicit limitations if unavailable; cancellation unsupported behavior tested;
- real-model validation requested by evidence plan (`VG-03`) at adopted revision/pin; no model downloads/copies/relocations unless explicitly authorized separate campaign;
- correct non-claims: raw timings vs statistical/performance claims; memory peaks; supported dtype/model/architecture scope.

**Acceptance criteria:**
1. Overlap is demonstrated by event/fence ordering or equivalent evidence, not wall-clock speculation alone; no hidden global synchronizations/copies; intended ordering validated.
2. Numerical parity/correctness preserved for enabled scope; fallback/isolation explicit; memory/accounting residue zero on clean shutdown.
3. Failure/rollback paths validated on hardware for critical enabled scope or explicitly documented as limitations with corresponding production/overlap claims restricted.
4. Cancellation semantics honored (unsupported in-flight remains retained; no false cancel/reuse).
5. Manual validation remains NOT TESTED unless separately executed and recorded.
6. No production readiness, arbitrary-model/dtype, multi-context/thread or populated paged-KV claim added.

**Gate outcome:** Enables review for production readiness; does not authorize production claim or expansion beyond validated scope.

## 9. Phase P1 — Production-readiness gate, endurance and manual validation (proposed; currently NO-GO)

**Scope:** final gate and evidence for any production-readiness claim within explicitly validated scope.

**Dependencies:** V1 accepted; all prior phases complete; deployed/pinned revision/native manifest verified; all applicable unresolved issues closed or explicitly excluded/accepted with owner; hardware/device-loss/failure-injection/endurance evidence; manual validation executed if claimed.

**Acceptance criteria (deliverables and evidence):**
1. Complete evidence package at exact pinned/runtime/native revisions: automated CPU/CUDA tests, hardware overlap/failure-injection/device-loss/cancellation validation, numerical parity, memory/budget invariants, unsupported-case rejection, regression suite results.
2. Endurance/soak evidence under repeated allocation/transfer/release/drain/error scenarios with bounded history/tracking (`D11`) and stable memory/resource counts; no unbounded growth or stale-handle acceptance.
3. Deferred provider/consumer issues relevant to production scope fixed/verified; any remaining accepted limitations documented with impact and operator guidance. No unresolved high-severity blockers in enabled scope.
4. Device/context loss and recovery policy validated/tested to extent claimed; no in-process recovery claimed unless independently implemented/validated; fail-closed/process-restart behavior demonstrated.
5. Manual validation procedure executed and separately recorded if production claim requires it; otherwise remains NOT TESTED and claim explicitly bounded.
6. Hub/cross-repository contract register, version, native manifest, dependency pin, evidence links and next actions synchronized and acknowledged by owning conversations.
7. No production claim outside exact validated models/dtypes/architectures/devices/contexts/settings; no performance/overlap claim beyond measured protocol.

**Gate outcome:** Production readiness only if all criteria pass and separately approved. Current status **NO-GO**.

## 10. Cross-phase validation strategy (proposal)

| Evidence class | Purpose | Minimum phase / notes |
|---|---|---|
| Documentation/architecture validation | Links, cross-references, proposed-vs-implemented labels, lifecycle/accounting consistency, owner/acceptance completeness, exact HEAD/pin consistency. | D0/C1; no code needed. |
| CPU/unit/contract tests | State machines, identity/generation rejection, budget/accounting invariants, error mapping, bounds/backpressure, release/retention, no double finalize. | I1/I2; deterministic and repeatable. |
| Deterministic failure injection (CPU/contract/mock) | Pre/post-submission failure classes, partial transfers, failed completion/release, poisoned accounting/lock cleanup, stale observations. | I1–I3; distinguishes simulated/unit evidence from hardware. |
| Hardware normal-path validation | RTX/CUDA functional parity, event/fence ordering, lifecycle cleanup, zero leaks/residue on validated fixture/model scope. | I1/I3/V1; exact device/driver/model/settings recorded; no fault-recovery claim from normal-path pass. |
| Hardware fault injection/device-loss/cancellation | Failure retention/quarantine, drain/shutdown, partial failure, cancellation-unsupported handling, device-loss behavior if claimable. | I3/V1/P1 (`VG-02`); explicitly document unavailable hooks/limits. |
| Overlap/performance measurement | Targeted event/fence timeline, concurrent transfer/compute ordering, host/device peaks, raw timing vs statistical claims. | V1 (`VG-04`); protocol defined before measurement, no premature claim. |
| Real-model validation | Supported real model(s)/dtype/placement partial/full workflow parity, cleanup, fallback counters where applicable. | I3/V1/P1 (`VG-03`); local model environment explicit, no downloads/copies unless separately authorized. |
| Manual validation | Human-executed procedure recorded separately from automated tests. | P1 if required; otherwise NOT TESTED. |

## 11. Explicit exclusions / prerequisite reminders

- **No implementation of this plan is authorized.** Phases I1–P1 are gated proposals; D0 does not pre-approve C1/P0 or any code.
- **Provider adoption is separate:** P0 must be separately authorized; current pin remains `55166f9` during design. No mixed 13/14-patch native tree.
- **Initial async scope excludes:** populated model-level GPU paged-KV fork (`D01`/`XR-02`), generic `Context::memory()` mutation during active GPU paged-KV (`D02`), concurrent cross-thread group mutation requiring native single-call atomicity (`D03`), paged-KV COW byte-rollback dependence (`D08`), multi-context/multi-thread mutation, raw-FFI/multi-device event interop, in-process GPU reset/device-loss recovery and in-flight CUDA cancellation guarantees. Any widening requires new contract, provider acknowledgment and validation.
- **Deferred provider/consumer findings:** `D04`–`D11`, `RF-D01`–`RF-D10`, `VG-01`–`VG-04` remain tracked; none is silently marked fixed.
- **Non-claims:** no overlapped pipeline, scheduler, prefetch engine, transfer job/queue, public API/ABI, runtime behavior, pin/native/model change, performance or production claim. Manual validation **NOT TESTED**.
