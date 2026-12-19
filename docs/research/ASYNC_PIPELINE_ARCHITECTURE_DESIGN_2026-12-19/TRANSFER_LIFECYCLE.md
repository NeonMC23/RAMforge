# Conceptual Transfer Lifecycle — Future Asynchronous Expert Transfer

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream  
**Status:** **PROPOSED LIFECYCLE — NOT IMPLEMENTED; NO IMPLEMENTATION AUTHORIZED**  
**Observed state:** RAMforge `49b25214df0058e1ce81e680a4f1c01e24190ead`; forgeCORE public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c`; RAMforge pin `55166f98327187c45be245c7b734e90555ab2192`.  
**Manual validation:** **NOT TESTED**. No code, API/ABI, state type, scheduler, transfer queue or runtime behavior is defined or authorized here. State names are descriptive requirements for future discussion, not API names.

## 1. Scope and relationship to existing behavior

The lifecycle coordinates a future SSD → RAM → VRAM transfer job under a shared RAMforge/forgeCORE contract. It composes:

- RAMforge demand/SSD/RAM staging, validation, host/device budgets, policy scheduling, publication decision and diagnostics;
- forgeCORE native resource identity/generation, leases/retention, ordered completion, copy/COW/release primitives, validation, safety/quarantine.

It does not alter current synchronous callback upload/bind/release, current staged-layer pipeline, R13 async operations or R14 release behavior. Those remain implemented per their documented scopes. The new lifecycle is needed because no current contract provides an asynchronous expert-transfer job with owned host staging lifetime, cancellation/completion distinction, completion-time accounting and safe publication across decode steps.

**Initial scope assumptions:** one process, one CUDA device, one owner context/decode thread for mutation, one active/in-flight execution context, bounded demand-driven policy (optional bounded speculative hints), no populated model-level paged-KV fork, no generic `Context::memory()` mutation while GPU paged-KV is active, no concurrent group mutation, no paged-KV COW byte-rollback dependency and no in-process GPU reset. These remain proposals pending explicit forgeCORE convergence; see [`RAMFORGE_FORGECORE_BOUNDARY.md`](RAMFORGE_FORGECORE_BOUNDARY.md).

## 2. Separation of three independent axes

The lifecycle must not collapse ledger, transfer and residency/publication into one state machine:

| Axis | Purpose | Example states (descriptive only) | Key rule |
|---|---|---|---|
| **Job / transfer lifecycle** | Controls policy ownership, submission, completion, failure, cancellation and publication eligibility | Prepared/Admitted → Submitted/Pending → Completed or Failed-Retained; CancelRequested → Cancelled only with proof; terminal Retired after cleanup proof | Submission is not completion; timeout is not failure-free completion; failed/partial never publishes. |
| **Memory/accounting ledger** | RAMforge-owned host/device charge and resource backing | Requested → Reserved → Allocated → Committed; ReleasePending; Released; Quarantined/retained | Separate host/device authorities; no release before native proof; pending-release/quarantine still charged. Existing `DeviceMemoryBudget` Reserved/Committed/PendingRelease and host budget held-charge semantics constrain future mapping. |
| **Native resource/binding lifecycle** | forgeCORE-owned resource identity, generation, binding/retention, destruction | Active/Bound, ReleaseRequested, operation/retention outstanding, Destroyed, Failed/quarantined | Exact `(resource,generation)` and binding generation; physical Destroyed after payload drop/release proof; provider owns native facts. |

A job may be **transfer Completed** while resource bytes remain **Committed/charged/resident**. A resource may be **ReleaseRequested** while still **In-flight or retained**. A failure may leave the job **Failed-Retained** while charges remain **Quarantined**. Any future contract must represent these dimensions explicitly rather than infer one from another.

## 3. Identity and generations

Every future job/resource observation must bind to:

- **Job identity:** unique within a runtime/scheduler epoch; not reused for retry/replay. A restart produces a new epoch/identity; interrupted unknown jobs are not replayed.
- **Model/context/runtime epoch:** ties the job to a specific model load, context incarnation, runtime instance and device; completion from an old epoch cannot apply to a newer model/context/device.
- **Exact native resource identity/generation:** nonzero exact resource id and resource generation; binding/execution generation validation at mutation/publication; stale handles/observations rejected without mutating current state.
- **Owner/charging identity:** RAMforge host/device reservation or owner-buffer identity and job association; prevents finalizing one job's charge from another job's stale observation.
- **Version identity:** shared async transfer contract version and provider/native manifest compatibility; unsupported version fails closed rather than silently falling back.

Completion/retry rules:

- Repeated observations of the same terminal lifecycle/ledger/native state are idempotent and cannot double-release charges or double-publish.
- A retry is a **new job** with new identity after all preconditions are revalidated and previous source/destination ownership is proven safe; pre-submission errors may release cleanly and be re-requested, while post-submission unknown/failed state cannot be retried in place.
- No background/restarted worker may bypass the single-writer supervisor/journal boundary or overwrite a newer model/context generation.

## 4. Job lifecycle states (proposed)

| State | Entry condition | Allowed exits | Publication/reuse allowed? | Resource/accounting posture |
|---|---|---|---|---|
| **Prepared / Admitted** | Demand/source/budget policy preconditions pass; job identity assigned. | Submitted/Pending; Rejected/Cleaned; CancelRequested (before submission only may become Cancelled). | No. | Host/device reservations may exist; no native transfer accepted yet. |
| **Submitted / Pending** | Native boundary accepted transfer and retained required source/destination/leases; completion not proven. | Completed (proof); Failed-Retained (observed failure/uncertainty); CancelRequested. | No. Destination never published/consumed. | Host/device charges held; in-flight marker set; native access possible. |
| **Completed** | Native completion proof observed and validated for intended ordering. | Publication/consumption eligibility (separate axis); eventual ReleasePending after policy decision. | Eligible for publication only at owner mutation boundary; not automatically consumed. | Completed-byte marker set; in-flight cleared only per contract; allocated/committed charge remains until release. |
| **Failed-Retained** | Native failure, partial transfer, failed wait/fence, uncertain cleanup, stale/conflicting critical error after side effects. | Cleanup/release only after proof; process restart if quarantine; Retired after proof. | Never. | Source/destination/leases/charges retained; mark Quarantined where safety/unproven; no finalize/reuse. |
| **CancelRequested** | Policy requests cancellation/supersession before/after submission. | Cancelled only if native proof shows no access remains and ownership cleanup complete; otherwise remains CancelRequested/Pending or falls to Failed-Retained if uncertain. | Never while pending; partial/unproven never publishes. | Everything retained until proof; unsupported cancellation leaves state unchanged (per existing provider behavior). |
| **Cancelled** | Cancellation completion proves native access stopped (or resources never submitted) and ownership retained/discarded safely per contract. | Retired after cleanup proof. | Never for a partial/aborted destination unless explicitly overwritten/proven safe in a new job; initial proposal discards/quarantines destination. | Clean pre-submission cancellation releases resources/charges after proof; post-submission cancelled bytes stay tracked until native quiescence and safe discard. |
| **Retired** | Terminal bookkeeping after proven cleanup/observation retention policy; no physical resources or checks still pending except bounded diagnostic history. | None (history eviction only). | No reuse of old identity. | All charges released after proof or explicitly classified quarantined with next action/process restart; history bounded. |

### 4.1 Transition table

| From | To | Trigger / proof | Guard |
|---|---|---|---|
| Prepared/Admitted | Submitted/Pending | Native submission accepted and required source/destination/leases retained. | Exact validation passed; source lifetime guaranteed; no excluded path; no conflicting mutation. |
| Prepared/Admitted | Cancelled/Cleaned | Canceled/denied before native submission; no native side effects. | Reservations/buffers already allocated are safely released/canceled; otherwise retains fail-closed. |
| Submitted/Pending | Completed | Targeted native completion proof; typed success observation. | All transfer writes complete/visible per contract; not merely queue acceptance/event record. |
| Submitted/Pending | Failed-Retained | Native failure, partial transfer, wait/fence error, failed synchronization or uncertain timeout/cleanup. | No destination publication; retain all potentially accessed resources. |
| Submitted/Pending | CancelRequested | Cancellation/supersession policy request. | Request is recorded; state remains pending until proof; unsupported cancellation does not free. |
| CancelRequested | Cancelled | Proof no native source read/destination write remains and ownership outcome (discard/quarantine) complete. | Only where cancellation primitive/validation supports it; otherwise do not transition. |
| CancelRequested | Failed-Retained | Cancellation uncertain/fails or native access state unknown. | Retain/quarantine; no reuse. |
| Completed | Publication decision | Separate RAMforge policy gate + forgeCORE binding validation/proof. | Validation/completion proof, non-stale generation, single-owner context, no conflict. A failed publication does not make transfer Failed; it blocks that use and retains/rolls back destination per contract. |
| Failed-Retained / Cancelled | Retired | Native release/completion proof and RAMforge ledger finalize (or explicit quarantine terminal with restart requirement). | No unproven charge released; failed/quarantined ownership remains visible. |
| Completed (resource) | ReleasePending → Released | Separate eviction/release policy proof. | Exact-generation Destroyed/quiescence + owner release; not inferred from job Completed alone. |

No transition may skip from Submitted/Pending or CancelRequested directly to Released/Reusable or to publication; proof and cleanup are mandatory gates.

## 5. Cancellation semantics (proposed contract requirement)

1. **Request vs completion:** The contract must expose a cancellation request separately from cancellation completion. A request never authorizes freeing source, destination, leases or charges.
2. **Operation-class support:** The provider contract must state whether cancellation is supported before submission, while queued, while native work is pending, or for specific future transfer primitives. Current R13 pending CUDA operations return `CancellationUnsupported` and remain pending; the initial proposal assumes **no in-flight CUDA cancellation guarantee** and no live hardware cancellation claim.
3. **Unsupported/incomplete request:** If cancellation is unsupported or not yet proven, job stays pending/cancel-requested, retains source/destination/leases/charges; RAMforge may stop scheduling it for publication and mark it superseded for policy, but cannot reuse/free it or report Cancelled.
4. **Supported cancellation proof:** Future cancellation completion would require provider proof that no further source read/destination write/native access remains (or resources are quarantined never to be reused/freed), plus explicit ownership outcome. Partially written destination is never considered completed/valid and is not published; it is discarded/quarantined until overwritten by a new allocation or proven destroyed.
5. **Scheduler behavior:** Supersession/cabled queued work may be dropped before submission with clean reservation release; in-flight transfers are not canceled by dropping local handles. Timeout/error of a wait is not cancellation completion.
6. **Acceptance criteria (future):** CPU/contract tests for all state transitions and repeated observation; provider tests for supported/unsupported cancellation; hardware tests only if a real cancellation primitive is added and independently validated. Until then contract/UI/docs must state in-flight cancellation unsupported.

## 6. Error model and partial-transfer semantics (proposed)

### 6.1 Error classes to be agreed with forgeCORE

| Conceptual class | Typical phase | Side-effect classification | Required RAMforge behavior |
|---|---|---|---|
| Invalid argument/configuration/geometry/alignment/dtype/device/context | Before native allocation/submission | No native side effects expected; validation rejects. | Release clean reservations/owners; record decision; no retry loop. |
| Stale generation/identity/conflict/busy | Validation/before mutation | No mutation expected. | Reject observation/publication; refresh/retry as new job if safe; do not touch current generation. |
| Capacity/budget/backpressure (host/device) | Admission | No transfer started; allocation may be absent. | Defer/reject within bounds; no unproven charge leak. |
| Unsupported operation/cancellation/placement | Admission/cancel/publication | No side effects for pre-submit validation; cancellation-unsupported leaves pending unchanged. | Keep scope honest; no fallback presented as GPU; retain pending job. |
| Native submission/transfer/check failure | During/after submission | Uncertain: native work may exist/partial writes possible. | Fail closed; retain/quarantine; no publication/free; typed error; no replay. |
| Completion wait timeout/not-ready | During pending observation | Job still pending, not a native failure by itself. | Leave pending/retain; keep timeout distinct from failure/completion. |
| Quarantine/shutdown/process safety | Any post-submission or cleanup failure | Native safety state terminal; resources retained until process exit. | Refuse new admissions; expose restart-required; do not claim in-process recovery. |
| Cleanup/release/budget finalization failure | Release/eviction/shutdown | Native destruction or ledger proof incomplete. | Keep PendingRelease/quarantined charge and owner; track/retry cleanup where safe or fail closed; never reuse. |

The shared contract must provide stable, typed semantic classification that RAMforge can map without parsing arbitrary native strings; message text is diagnostic only. Existing RAMforge string-based classification gaps (`RF-D06`/deferred P2) must not be expanded into the new pipeline.

### 6.2 Partial-transfer rules

- A partially read host slice is not validated-ready; a partially written destination is never Completed/published/consumed.
- Partial/observed bytes may be exposed for diagnostics only as a failed/incomplete classification; they never advance host/device released counters or consumption counters as success.
- Multi-block/multi-copy operations follow the provider contract's failure semantics. In particular, existing paged-KV COW failure preserves original mapping but may modify spare destination bytes (`D08`); the initial async pipeline excludes paged-KV COW byte-rollback dependency.
- On failure after earlier successful copies within one operation, the contract must state whether destination bytes are rolled back or marked scratch/quarantined; RAMforge must not assume untouched destination bytes without contract evidence.
- No implicit overwrite/reuse of failed destination is allowed unless a new job explicitly targets proven-safe scratch ownership; otherwise destroy/quarantine and reallocate with a new identity.

## 7. Lease/retention and ownership lifecycle (proposed)

| Interval | RAMforge responsibility | forgeCORE responsibility | Required shared guarantee |
|---|---|---|---|
| Pre-submission/admission | Hold host/device budget reservation; own source staging; validate ranges/model/placement. | Validate target native preconditions at allocation/submission. | Rejected pre-submit work releases cleanly; no partial native ownership. |
| Submission/queued/pending | Keep host staging owner and destination reservation/owner handles; never reuse/free; record policy state. | Establish native operation lease/retention and read/write leases for exact source/destination generations; prevent eviction/destruction while access possible. | Explicit mapping between job lifetime and native lease lifetime; host source cannot be freed while native may read it. |
| Completed transfer/pre-publication | Own destination owner/charge; decide publication at owner boundary; release staging only after no native access. | Release operation-only retentions as defined; keep native resource payload/owner until release policy; validate exact resource/binding generation at publication. | Completion proof distinguishes transfer finished from resource released; publication uses exact generation and safe owner boundary. |
| Published/consumed | Hold cache/residency metadata, budget charge; prevent eviction while compute may use resource; schedule only valid dependencies. | Retain resource/leases while bindings/compute operate; detect/observe native failures/quarantine; prevent concurrent mutation conflicts. | No release/rebind/free while compute access possible; stale binding rejected; single-owner mutation boundary. |
| Release request/pending | Request policy release, hold owner/charge, exclude from reusable capacity. | Retire logical binding/registry as needed; keep payload until outstanding operations/leases/retained references gone; report exact completion. | Pending-release charged; Destroyed only after payload drop/quiescence proof; failure retained. |
| Failure/uncertainty | Keep charges/owners/metadata; stop admissions for affected scope; expose diagnostics/restart need. | Retain/quarantine resources, refuse unsafe shutdown, expose process-wide safety state. | No free/finalize on unproven state; no in-process recovery claim. |

## 8. Accounting and budget lifecycle (proposed)

### 8.1 Required accounting transitions

The distinct byte concepts used here without conflation are **Requested bytes**, **Reserved bytes**, **Allocated bytes**, **Committed bytes**, **In-flight bytes**, **Completed bytes**, **Released bytes** and **Quarantined bytes**, plus the ledger state **PendingRelease**. Host and device values are separate authorities.

| Event | Host accounting | Device accounting | Notes |
|---|---|---|---|
| Demand/source admitted | Requested bytes recorded | Requested bytes recorded (destination plan) | No charge held yet. |
| Budget reservation succeeds | Reserved charge held | Reserved charge held | Must occur before corresponding physical allocation where possible. |
| Host staging allocated | Allocated bytes tracked; host charge still held | — | Host ledger remains authoritative for host charge; allocation fact separate from ledger state. |
| Device allocation exists / native owner accepted | — | Allocated/committed per ledger transition; charge held | `DeviceMemoryBudget` Reserved→Committed cannot be conflated with transfer completion. Native outside-ledger allocations remain excluded. |
| Read/transfer submitted | Host In-flight for read; host staging In-flight when native DMA may read it | Device In-flight while native operation pending | Completion proof required to clear in-flight. |
| Read complete | Host read-complete byte count/report; host staging charge still held | — | Validation still required before device admission. |
| Transfer completion proof | Host in-flight cleared for source only when no native access remains | Completed bytes/transfer outcome observed; in-flight cleared per contract; committed charge stays | No release/finalize. |
| Publication/binding | Host staging may return to pool only after native proof | Resource is Committed/resident/published; charge stays | Publication not a byte transfer or release. |
| Release requested | Host staging/charge release path starts only when no access | Ledger charge → PendingRelease (still used/charged) | Exclude pending-release bytes from available capacity. |
| Native release proof + ledger finalize | Host charge released; capacity reusable by new allocation | Device charge Released; capacity reusable by new allocation | Only proof permits finalization/reuse. |
| Failure/uncertainty | Keep host staging/charge; mark retained/quarantined if cleanup unproven | Keep Reserved/Committed/PendingRelease/Quarantined charge; no finalize | Failed entries remain visible/diagnosable and non-wedging for safe cleanup. |

### 8.2 Invariants

1. Host requested/reserved/allocated/in-flight/completed/committed/released/quarantined definitions are tracked independently; no counter advances two semantic states at once without explicit transition.
2. Device committed/live/pending-release/available/free figures are derived consistently from ledger/resource ownership; `pending-release` bytes are never added to immediately available capacity.
3. Native consumption/fallback counters are separate evidence; current R13 async counters increment at submission (provider `D06`) and must not drive completion-time budget/admission truth until corrected/contracted.
4. Releases/finalizations are idempotent and exact-once; repeated completion observations cannot release twice.
5. Failures never inflate Released/Free counts; retained/quarantined bytes are separately visible and included in pressure/accounting limits.

## 9. Observability (proposed, bounded)

Minimum job/lifecycle observability:

- job identity/epoch/model/context/device generations; demand provenance and coalescing linkage;
- source/model slice/range summary and expected/actual byte sizes; destination resource identity/generation/binding generation; provider contract/native manifest version;
- job lifecycle state plus failure class/reason and publication/rejection result;
- separate host/device ledger state (reserved/committed/pending-release/quarantined/available) and job in-flight/completed bytes;
- targeted completion observation counts/wait duration/timeout outcomes; lease/retention counts at release; native release state/Destroyed/Failed/quarantine;
- scheduler counters: queue depth, admitted/coalesced/rejected/deferred/cancelled/superseded/completed/failed jobs and bounded wait reasons;
- raw timing fields clearly separated from performance claims; no overlap/throughput claim without a measured protocol;
- bounded history/ring buffers/retention for jobs, transitions and failure details, with explicit overflow/backpressure behavior.

## 10. Shutdown, device/context loss and recovery lifecycle (proposed)

1. **Admission stop:** RAMforge transitions service/scheduler to draining/failed; no new reservations/jobs; supervisor/journal invariants preserved.
2. **Classify active work:** distinguish already queued/not submitted (safe cancel/release if capacity/charge clean), pending native operations (retain/observe; cancellation only if supported), published consumption (wait for compute completion proof), pending releases (drain/wait or retain).
3. **Bounded drain:** wait for completion/release proofs up to a configured timeout; timeout is explicit incomplete, not success. No in-flight resource freed because a timeout elapsed.
4. **Cleanup/shutdown:** release only proven quiescent resources; finalize ledger only then; request native runtime shutdown only when managers/runtime show no unresolved active operations/retained owners/quarantine preventing it.
5. **Failure/quarantine/device loss:** any unproven state remains Failed-Retained/Quarantined with charges/owners retained; native safety latch/device/context loss may require process restart. No in-process GPU reset/context recovery is promised; no automatic replay of interrupted/unknown jobs.
6. **Post-restart:** new epoch/job identities; re-derive model/context/resource state from fresh load; historical retained explanation/diagnostics retained in logs where possible; unknown old jobs never silently reported Completed/Released.
7. **Operator diagnostics:** explicit retained counts/bytes/reasons, last completion/failure status, whether retry cleanup is safe versus process restart needed, and bounded transition history.

## 11. Acceptance criteria for a future lifecycle contract (not implementation authorization)

1. Jointly reviewed state model covers Prepared/Submitted/Completed/Failed-Retained/CancelRequested/Cancelled/Retired plus separate ledger and native binding axes; every transition has proof and owner.
2. Submission, completion, publication, consumption, release request, native Destroyed and ledger Released are distinguishable in contract tests and diagnostics.
3. Cancellation request/completion and unsupported-cancellation behavior are explicit and tested without early free/reuse.
4. Pre-submission errors clean up completely; post-submission failures retain/quarantine resources/charges and never publish partial destinations.
5. Repeated observations are idempotent; stale/mismatched generations are rejected; retries use new identities; restart never replays unknown jobs.
6. Host/device ledgers remain separate; pending-release/quarantined bytes remain charged and excluded from available capacity; no double release on repeated observation.
7. Shutdown/drain timeout never frees unresolved resources; provider quarantine/restart requirement is surfaced; no in-process recovery claim.
8. Lifecycle behavior is validated on CPU/contract/failure-injection tests and, where hardware behavior is claimed, RTX/CUDA hardware tests with explicit evidence classification. Manual validation remains **NOT TESTED** until executed and recorded.

**Non-authorization:** these acceptance criteria define what a future contract must demonstrate; they do not authorize implementation or make the proposed lifecycle an implemented guarantee.
