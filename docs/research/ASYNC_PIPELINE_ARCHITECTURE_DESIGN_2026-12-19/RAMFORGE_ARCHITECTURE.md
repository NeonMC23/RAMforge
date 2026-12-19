# RAMforge Architecture — Future Asynchronous SSD → RAM → VRAM Expert Transfer

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` — RAMforge workstream  
**Status:** **PROPOSED ARCHITECTURE — NOT IMPLEMENTED; NO IMPLEMENTATION AUTHORIZED**  
**Observed state:** RAMforge `49b25214df0058e1ce81e680a4f1c01e24190ead`; forgeCORE public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c` (read-only reference); RAMforge forgeCORE pin `55166f98327187c45be245c7b734e90555ab2192`; native upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; pinned native tree 13 patches / 29 files vs provider main 14 patches / 29 files.  
**Manual validation:** **NOT TESTED**. Documentation/architecture validation only; no implementation, scheduler, pipeline, API/ABI, dependency pin, native build, model load or hardware test was performed.

**Normative language:** “Implemented” describes current repository facts. “Proposed”, “must” in acceptance criteria and “future” describe an architecture proposal that requires forgeCORE agreement, a separately authorized implementation campaign and hardware/CPU validation. Nothing in this document authorizes code or interface work. A RAMforge proposal is not an accepted cross-repository contract until the forgeCORE owner explicitly acknowledges it.

## 1. Purpose and scope

The future subsystem is intended to let RAMforge prefetch or demand-load model/expert bytes from SSD into bounded host RAM staging and transfer them into VRAM while decode/compute proceeds only on dependencies proven safe. RAMforge owns orchestration, admission, budgets, cache/eviction, staging/read policy, model/runtime lifecycle, diagnostics and recovery policy. forgeCORE owns native resource allocation/identity, exact generations, native leases and retention, synchronization/completion primitives, native validation, D2D/COW primitives and native failure/quarantine behavior.

Existing evidence is insufficient for an implemented overlap pipeline:

- host staging and the staged-layer replacement path already perform file reads into bounded pinned host memory and submit H2D batches, but they are not an integrated SSD→RAM→VRAM expert transfer job scheduler;
- callback-scoped CUDA expert demand is synchronous on the decode thread with temporary pinned upload staging and targeted wait; it is not an asynchronous transfer job with owned host-buffer lifetime across decode steps;
- R13 async operation/copy handles provide targeted completion/leases for specific native operations, but no in-flight CUDA cancellation, no general async host-staged upload job boundary and no completion-time consumption accounting guarantee;
- RAMforge’s pinned forgeCORE revision predates provider stabilization corrections and native patch 0014; the provider compatibility decision is in [`PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md).

**Initial scope assumptions for the proposal (remain proposals pending forgeCORE convergence):** single process, single CUDA device, one owner context/decode thread for all mutation, one active/in-flight execution context, demand-driven foreground transfer with optionally bounded speculative hints, no multi-context/multi-thread group mutation, no populated model-level GPU paged-KV fork, no generic `Context::memory()` mutation while GPU paged-KV is active, no paged-KV COW byte-rollback dependency, no in-process GPU reset/device-loss recovery, and no in-flight CUDA cancellation guarantee. Explicit exclusions and conditions are in [`RAMFORGE_FORGECORE_BOUNDARY.md`](RAMFORGE_FORGECORE_BOUNDARY.md).

## 2. Existing implemented baseline (facts, not proposals)

| Baseline area | Implemented scope | Architectural relevance / limit |
|---|---|---|
| Host staging | Bounded pinned-pool allocation/reuse, host file reads (direct/copy), coalescing, bounded worker concurrency/outstanding bytes, async host-read job state, lifecycle cleanup/release in staged pipeline paths. | Reusable source/read foundation; not a cross-layer async job scheduler. Existing cleanup/rollback behavior is source-fixed; hardware staging failure injection remains unvalidated (`VG-01`). |
| Staged-layer pipeline | Single-context prepare → asynchronous H2D submission → caller may run active selection → commit waits/validates transfer and activates pending layers; abort/discard and rollback cleanup paths exist. | Demonstrates bounded host→device transfer and ownership mechanics for layers; no expert-job scheduler/prefetch policy or general async expert job contract. |
| Expert cache/weight streaming | Host cache windows/pins, bounded SSD→RAM weight streaming, optional worker runtime, demand/prefetch priorities, budget accounting and cancellation of host-side work. | RAMforge already owns host cache policy and budget; future pipeline must reuse/defer to these invariants rather than create a parallel budget authority. Deferred P2 accounting races/packing limits constrain concurrent speculative mutation. |
| Callback-scoped CUDA demand | Actual post-top-k selection triggers synchronous decode-thread allocation/upload/bind/release with separate host/device budgets and native fallback observations. | Validated on fixture and real-model partial-offload scopes. Upload waits only its own transfer and is synchronous; host staging lifetime is callback-scoped. Not an async overlap contract. |
| Quiescent external CUDA experts | Explicit device-buffer ownership, admission/budget reservation, group bind/replace/unbind at quiescent boundaries, deferred release with completion observations. | Reference for RAMforge ownership/metadata and fail-closed release accounting; not callback-scoped or overlapped. |
| Device budget ledger | Separate per-device logical ledger with reserved, committed and pending-release charges; pending release remains charged until finalized. | Authoritative for RAMforge-managed device budget; native model/context/compute allocations remain outside this ledger and are never silently included. |
| Host budget ledger | Shared logical host budget used by expert cache/staging/KV paths; charges remain until explicit release. | Separate authority from device ledger; host and device bytes are never combined into one physical cap. |
| GPU operational state | Bounded operational state model/admission readiness, quiescence checks, ordered cleanup and shutdown, fail-closed behavior when native cleanup cannot be verified; no in-process GPU reset. | Future recovery/drain policy must preserve these fail-closed transitions and not weaken them. |
| Supervisor/journal | Bounded durable supervisor state, single-writer lock, checksummed journal/snapshots, torn-tail/unknown-outcome recovery without replaying unknown outcomes. | Any future job/scheduler state must not bypass single-writer ownership or implicitly replay uncertain transfers after restart. |
| forgeCORE provider foundation | Native resource identity/generation/lease/retention registry, targeted event/fence ordering, transfer/async operation completion primitives, deferred-release completion, paged-KV copy/fork/COW primitives and process-wide safety quarantine. | Provider facts are authoritative for native ownership/synchronization. Existing provider guarantees stop short of the new async transfer job contract and have documented deferred blockers. |

## 3. Architectural principles and invariants (proposed)

1. **Policy stays in RAMforge; native mechanisms stay in forgeCORE.** RAMforge decides what/when/priority/eviction; forgeCORE decides how a native resource is safely allocated, retained, ordered, completed, released or quarantined.
2. **No submission equals completion.** Queue acceptance, transfer submission, event recording and observed compute consumption are distinct. Publication/consumption requires the contract’s completion proof.
3. **No release equals logical cleanup.** Budget/ledger release and physical buffer reuse require native destruction/quiescence proof. Logical retirement or eviction request does not release a charge.
4. **Host and device ledgers remain separate.** Every job reports host-domain and device-domain bytes independently; no cross-domain aggregate is presented as a physical cap. Native-owned allocations outside RAMforge ledgers remain visibly excluded.
5. **Single owner/mutation boundary.** All native context, expert binding, group replacement and resource publication mutations occur on one owner thread/context. No initial pipeline mutation runs concurrently across threads/contexts.
6. **Fail closed on uncertainty.** Unknown completion, partial transfer, failed synchronization or unverified cleanup never publishes a destination, never frees a resource, never finalizes budget and never silently retries with the same identity.
7. **No hidden copy or hidden global synchronization.** Transfer bytes, host staging bytes and native consumption `copied_bytes` are distinct. Completion is observed through targeted ordering/fences, not automatic global device/backend synchronization.
8. **Boundedness.** Queues, job metadata, staging pools, tracking tables and diagnostic history have configured bounds and explicit rejection/backpressure behavior.
9. **Explicit exclusions are enforced, not implied.** Populated model-level paged-KV fork, generic `Memory` mutation during active GPU paged-KV, concurrent cross-thread group mutation and COW byte-rollback semantics are outside initial scope unless provider-backed acceptance is recorded.
10. **Evidence honesty.** Proposed behavior is never described as implemented; hardware, CPU, fixture, fault-injection, quoted historical and manual evidence remain labeled separately.

## 4. Conceptual component map

| Conceptual component | Owner | Proposed responsibility | Current implementation status |
|---|---|---|---|
| Demand/policy coordinator | RAMforge | Normalizes actual routed demand and optional bounded speculative hints; assigns priority/provenance; coalesces duplicate intents; decides fallback/deny/defer. | No async pipeline coordinator; existing per-subsystem demand/cache policy exists. |
| Source/staging manager | RAMforge | Selects GGUF ranges, admits source reads, owns bounded pinned staging and host budget charge, validates staged slices before device use. | Existing host staging/pool/read-job and model datasource primitives; no integrated transfer-job ownership. |
| Admission/budget coordinator | RAMforge | Evaluates host and device reservations separately, queues/limits in-flight work, ensures no release before proof. | Existing host budget, device budget, GPU admission/preflight and staging plan pieces; no unified async job admission. |
| Transfer orchestration and publication gate | RAMforge | Submits native transfer at the owner boundary, retains source/reservation/owners, observes completion, publishes only after proof and rolls back/fails closed. | Synchronous callback upload and staged-layer transfer exist; no general async expert job contract. |
| Native resource/job lifetime layer | forgeCORE | Allocates native resources/buffers/views, enforces identities/generations, leases/retention, ordered completion primitive, D2D/COW primitives, native validation, quarantine. | Existing R12–R15 primitives and deferred-release/completion contracts; new async transfer-job contract is unresolved. |
| Runtime lifecycle/supervisor/diagnostics | RAMforge | Model/context lifecycle, drain/shutdown, recovery-required state, bounded job/history/operator diagnostics. | Existing supervisor/journal/GPU operational state; no async pipeline job records. |

## 5. End-to-end stages

Each stage below defines the responsible layer, conceptual inputs/outputs, ownership transition, preconditions, completion condition, failure outcomes, retained resources, accounting effects, backpressure behavior and observability. Terms such as “job”, “stage” and “record” are conceptual; no API/type/ABI is defined.

### Stage 1 — Model/expert demand identification

- **Responsible layer:** RAMforge policy/demand coordinator (with runtime integration hooks; forgeCORE supplies actual demand observations where applicable).
- **Inputs → outputs:** Model/context identity and generation, layer/tensor/selected-expert set, token count, demand provenance (actual demand vs policy hint), priority/age and cache state → normalized demand intent/request key with explicit provenance and a policy decision input. Speculative hints never masquerade as actual demand.
- **Ownership before → after:** Model/context ownership unchanged; no native resource transfer owner created yet. RAMforge owns the demand record.
- **Required preconditions:** Model/context operational and not failed/quarantined; request references validated model identity/layer/tensor/expert and supported placement/dtype policy; actual-demand path is at the authorized demand boundary; no unresolved mutation conflict.
- **Completion condition:** Demand is normalized, deduplicated where safe and admitted into policy evaluation (or explicitly rejected). No transfer completion is implied.
- **Failure outcomes:** Invalid/stale model or context generation, unsupported dtype/layout/placement or unavailable context → typed policy rejection/no work; quarantined/failed state → refuse new work; duplicate intent coalesces to existing job without new ownership.
- **Retained resources:** None created at this stage; a rejected/superseded demand retains only bounded policy metadata if needed for diagnostics.
- **Accounting effects:** Requested bytes may be computed for admission only; no host/device reservation or charge is created.
- **Backpressure behavior:** Bounded demand queue; when full, demand-priority work may supersede speculative hints; foreground demand is rejected/deferred with explicit reason. Policy never drops actual demand silently into fabricated completion.
- **Observability requirements:** Demand identity/provenance, model/context generation, layer/tensor/expert selection summary, dedupe/coalesce decision, policy priority/age, rejection reason and queue depth. Bounded retention.

### Stage 2 — SSD source selection and read admission

- **Responsible layer:** RAMforge source/staging manager and admission coordinator.
- **Inputs → outputs:** Admitted demand intent, validated GGUF/model metadata and tensor mappings, current source availability and host-budget/staging state → admitted read intent with exact file ranges, expected byte lengths, read grouping/order and host reservation intent, or explicit defer/deny.
- **Ownership before → after:** Model file/mapping ownership remains with RAMforge/model storage; read intent is RAMforge metadata; no buffer allocation yet.
- **Required preconditions:** Model identity and mapping correspond to the loaded model generation; ranges are nonzero/checked/bounded and within the artifact; source is readable and not being mutated/replaced; no duplicate active read for the same job key unless coalescing is proven safe.
- **Completion condition:** Source ranges and read plan are validated and host read admission is granted; this is not read or transfer completion.
- **Failure outcomes:** Source unavailable/changed/truncated, invalid/overlapping mapping or metadata, unsupported slice, host capacity unavailable → typed deferral/rejection; no buffer or native work is created; retry is a new evaluation/job with new identity.
- **Retained resources:** None physical; a pending/deferred request may retain bounded intent metadata. No host/device charge exists until reservation.
- **Accounting effects:** Requested bytes recorded; no reserved/allocated bytes yet. Host budget is checked before reserving in Stage 3.
- **Backpressure behavior:** Source read admission is bounded by host-budget headroom and worker/outstanding-byte limits; excessive demand is deferred/rejected rather than claiming capacity already reserved by other stages.
- **Observability requirements:** Artifact/model identity, source revision/range summary, requested bytes, read-admission decision, coalescing/denial reason and host-budget headroom snapshot.

### Stage 3 — Host staging allocation and ownership

- **Responsible layer:** RAMforge host staging/pool manager under host budget authority.
- **Inputs → outputs:** Admitted read intent and exact byte capacity → a RAMforge-owned pinned staging buffer/lease with a host-ledger charge and job association. The buffer is bounded and reusable only after proof of no reader/DMA access.
- **Ownership before → after:** RAMforge owns the logical reservation and, after allocation, the host buffer owner/lease. Ownership does not transfer to forgeCORE during host I/O; a future provider transfer contract must define how native retention sees the host source without transferring RAMforge's ledger responsibility.
- **Required preconditions:** Host budget reservation succeeds before allocation; size arithmetic is checked; capacity fits the configured staging/pool maximum; no prior buffer is still in use; pool metadata/accounting is authoritative.
- **Completion condition:** The staging allocation is acquired with an exact capacity and associated reservation/charge; allocation alone is not read completion.
- **Failure outcomes:** Host budget exhaustion, checked overflow, pool/native allocation failure or accounting mismatch → no partial job ownership; reservation is canceled if it has no backing allocation, or retained fail-closed if allocation state is uncertain. Reuse never occurs on uncertain ownership.
- **Retained resources:** On clear allocation failure: none (reservation canceled). On uncertain release/metadata failure: retain charge/owner and surface diagnostic; do not recycle.
- **Accounting effects:** Host domain: Requested → Reserved (charge held) → Allocated (physical staging buffer exists). Host reserved/allocated bytes are charged; device accounting is untouched. Established host facts may be committed/resident for policy counters while transfer progress remains separate; no state is treated as transfer completion.
- **Backpressure behavior:** If host reservation fails, defer/reject before allocation; bounded pool/outstanding-byte limits apply. Existing in-flight buffers cannot be evicted while a read or future transfer may still access them.
- **Observability requirements:** Staging identity/job link, reserved vs allocated capacity, host budget snapshot, pool reuse/allocation/peak bytes, allocation failure/cancel outcome, outstanding bytes and bounds.

### Stage 4 — SSD → RAM transfer

- **Responsible layer:** RAMforge source-read worker/staging subsystem (existing host read path or a future job-managed read within the same policy ownership).
- **Inputs → outputs:** Validated read intent + owned pinned staging buffer → completed host-read result containing the staging buffer, exact bytes read, per-range completion and read timing, or a typed incomplete/failure result. Contents are not yet validated/published.
- **Ownership before → after:** RAMforge owns the staging buffer before, during and after the read; worker access is bounded and joined/settled before buffer release. No native transfer owns the buffer yet.
- **Required preconditions:** Buffer allocation is committed to this read; source ranges remained valid; worker capacity/outstanding-byte admission succeeded; allocation and length arithmetic are checked; cancellation/supersession policy is known for host-side reads.
- **Completion condition:** All required ranges are read into the owned staging buffer and the read operation has completed successfully (no worker still writing). This is host-read completion only; it does not prove content validity or device transfer.
- **Failure outcomes:** Short/partial read, EOF/truncation, I/O error, checksum/length mismatch if applicable, cancellation before/during read or worker panic → read is failed/incomplete; partial bytes are never treated as valid model data. Where worker termination is proven, discard/release buffer safely; where ownership/termination is uncertain, retain fail-closed.
- **Retained resources:** Staging buffer and host charge remain until the read is proven stopped and the buffer can be released/returned to pool. Uncertain worker state retains the buffer/charge and marks the job/manager failed-required.
- **Accounting effects:** Host bytes are In-flight for the duration a read may access the buffer; on successful read completion the read-in-flight marker clears while allocated/reserved charge remains held. Failure clears in-flight only after proven quiescence; release of charge follows buffer disposal. Device domain unaffected.
- **Backpressure behavior:** Bounded worker count and outstanding-byte limit; queued reads wait or are canceled/superseded before start. Never reclaim a buffer currently being read.
- **Observability requirements:** Job/staging identity, bytes requested/read, partial range/member status, read groups/requests, wait/read durations, source error class, cancellation/supersession outcome, worker health and host outstanding/peak bytes.

### Stage 5 — Host-side validation and readiness

- **Responsible layer:** RAMforge validation/model-policy layer.
- **Inputs → outputs:** Completed host read with staging buffer, expected tensor/slice descriptor, model identity/dtype/shape/row-size/alignment information and placement policy → validated staging-ready descriptor, or typed rejection. Validation covers exact expected bytes/lengths, tensor/slice identity, supported dtype/layout/geometry, no partial read, source/model consistency and placement policy; no unsupported format is reinterpreted.
- **Ownership before → after:** RAMforge retains staging-buffer/charge ownership. A validated-ready state is RAMforge policy metadata; no device resource or publication exists yet.
- **Required preconditions:** Host read completion is proven for all required bytes; expected model metadata is available and current; destination placement/dtype policy is admissible; no stale model/context generation.
- **Completion condition:** Validated host slice is ready for device admission. This does not reserve device bytes, submit a transfer, complete a transfer or publish/bind resources.
- **Failure outcomes:** Length/geometry/dtype/placement/model mismatch or partial read → validation rejection; bytes are not eligible for device transfer/publication. Cleanup releases staging/charge after read is proven quiescent; retry uses a new job identity. If metadata is uncertain, retain fail-closed for diagnosis rather than fabricate readiness.
- **Retained resources:** Validated staging buffer/charge remain held while awaiting device admission. Rejected data releases staging only after quiescence; uncertain cases retain it.
- **Accounting effects:** Host allocation/reservation remains charged; read-in-flight marker is clear; no device reservation/charge yet. Validation outcome does not change native release state.
- **Backpressure behavior:** Un-admitted validated staging consumes host headroom; when device admission is blocked, policy limits how many validated buffers are retained and rejects/defers further reads before host exhaustion.
- **Observability requirements:** Validation outcome/code, model/slice/dtype/length comparisons, exact vs expected bytes, staging readiness state, age in ready queue, host retained bytes and rejection/hold reasons.

### Stage 6 — VRAM capacity admission

- **Responsible layer:** RAMforge device admission/device-budget policy, with forgeCORE supplying authoritative native device/resource validity observations at the actual allocation/submission boundary.
- **Inputs → outputs:** Validated staging-ready slice, target model/device/context identity, destination resource layout/alignment/byte size, separate device budget snapshot, pending-release/reusable-capacity facts and operational state → authorized device reservation/destination plan or typed defer/deny.
- **Ownership before → after:** RAMforge owns the logical device reservation/charge and policy metadata; forgeCORE owns actual native device allocation/identity once allocated. No destination is published or bound.
- **Required preconditions:** Target device/runtime is healthy and admits work (not quarantined/failed/draining); RAMforge device budget reservation succeeds before native device allocation; pending-release bytes remain excluded from immediately available capacity; reusable capacity is actually quiescent/free; exact destination geometry/dtype/device/alignment is supported; no conflicting job/lease/publication targets the destination.
- **Completion condition:** Device capacity is reserved and a destination/allocation plan is authorized; allocation/submission/publication remain later stages.
- **Failure outcomes:** Insufficient device capacity, pending releases not drained, native runtime not ready/quarantined, mismatched device/runtime or unsupported geometry/dtype → deny/defer with typed reason; uncommitted reservation is canceled if no native allocation exists. If allocation has started, failure follows Stage 7 retention rules.
- **Retained resources:** A granted reservation may hold device charge before allocation; if native allocation already exists, owner/native resource is retained until proven destroyed/released. Rejected admission creates no native resource.
- **Accounting effects:** Device domain: Requested → Reserved (charge held). If native allocation is performed, Allocated appears and, after successful native registration/acceptance, RAMforge ledger Commit may move Reserved → Committed. Completion is not implied by reservation/allocation/commit. Pending-release and quarantined bytes are not considered free.
- **Backpressure behavior:** Per-device in-flight/reserved-byte limits and bounded queue; reject/defer when headroom is insufficient rather than overcommit or count pending release as available. Eviction of unfree resources is not permitted as part of admission.
- **Observability requirements:** Admission decision/code, device/context identity, requested/reserved/committed/pending-release/reusable bytes, headroom, geometry/alignment/dtype checks, rejection reason and queue age.

### Stage 7 — RAM → VRAM transfer

- **Responsible layer:** Shared boundary: RAMforge authorizes/policy-owns source staging, destination reservation and job; forgeCORE owns native destination allocation if not already allocated, native resource identity/generation, leases/retention, ordered H2D submission and completion fencing. RAMforge must not call native/FFI directly or independently free a buffer native may access.
- **Inputs → outputs:** Validated ready staging buffer + device reservation/admission + exact destination/device/context and order requirements → native transfer accepted with owned native destination and a job/completion record, then targeted native completion proof with transferred-byte report/error. The transfer source must remain valid/owned for the entire native access interval under the shared contract.
- **Ownership before → after:** Before: RAMforge owns host staging/charge and logical reservation; forgeCORE owns native runtime/stream/event primitives and any device allocation. During: both source and destination remain retained; native operation leases/retention prevent eviction/destruction; RAMforge holds owner/budget metadata. After successful completion: host staging may be released only after no native access remains; device destination/owner remains RAMforge-managed/native-owned per contract until publication/consumption/release. Ownership does not silently merge or transfer RAMforge policy/ledger responsibility to forgeCORE.
- **Required preconditions:** Validated staged source and granted device reservation; source and destination exact identities/byte lengths match; correct device/runtime/context/stream ownership validated; native owner/views/alignment/access valid; no conflicting native lease/operation; single-owner mutation boundary; no excluded paged-KV/generic-memory path; provider contract version compatible.
- **Completion condition:** Native completion primitive proves all transfer writes are complete and visible for the contract’s intended ordering (targeted completion, not submission/queue acceptance or a global backend sync). Only then may the job enter Completed and become eligible for publication. Actual consumption is not proven by transfer completion.
- **Failure outcomes:** Pre-submission validation/allocation failure → release reservation/owner only when no native work exists; cancel reservation/cleanup with typed error. Post-submission error, partial transfer, failed wait/fence or uncertain completion → never publish destination; retain all potentially accessed host/device resources, mark job Failed-Retained/Quarantined and propagate typed error/fail-closed state. No silent retry on same identity/destination.
- **Retained resources:** On any post-submission failure or uncertainty: host staging/charge, destination device owner/allocation, native leases/retentions and budget reservations remain retained/quarantined. Release only after provider proves quiescence/destruction. Native safety quarantine may require process restart.
- **Accounting effects:** Host: staging bytes In-flight while native access is possible; allocation/charge stays held; only cleared/released after proof. Device: reservation → allocation → committed per ledger rules; In-flight while operation pending. On completion proof, transfer Completed marker sets and in-flight marker clears; allocation/commit charge remains until separate release. On failure uncertainty, bytes remain charged/In-flight or become Quarantined; never Released.
- **Backpressure behavior:** Bounded per-device/per-owner in-flight transfer count/bytes; no new submission when runtime busy/quarantined/native capacity unavailable; queue admission accounts for source/destination bytes already held. Timeout returns pending/not-ready; caller/scheduler does not reuse source/destination.
- **Observability requirements:** Job/resource/context generations, exact source/destination byte sizes, stream/owner identity conceptually, submission and completion timestamps/durations, targeted wait duration, bytes reported transferred/copied (distinguish staging vs native copy), native lease/operation retention counts, typed error class and quarantine state.

### Stage 8 — Native completion observation

- **Responsible layer:** forgeCORE owns completion/retention observations and targeted wait/query primitives; RAMforge owns polling/scheduling and policy decisions based on observations.
- **Inputs → outputs:** Native job/operation/resource completion observation (bound to job identity/context/resource generations) → idempotent state observation (Pending/Pending-not-ready, Completed, Failed/Retained, cancellation-unsupported/unsupported, release-pending/destroyed where applicable) delivered to RAMforge.
- **Ownership before → after:** Ownership does not change merely by observing completion: on secure completion, provider may release operation-owned internal retentions/leases according to its contract, while RAMforge still owns its staging/device reservation/owner metadata until policy release. On failure, retentions remain/quarantine.
- **Required preconditions:** Job was actually submitted/accepted under the contract; observation refers to the exact job/context/resource generation; queries/waits do not fabricate success from timeout.
- **Completion condition:** A terminal or pending observation is returned by the provider; only a proven successful terminal observation enables Stage 9. Repeated observation remains idempotent and does not double-release/re-account.
- **Failure outcomes:** Query/wait error or timeout after submission is uncertainty → retain/fail closed; provider-reported failure or process safety quarantine → terminal fail-closed/restart-required policy; stale/mismatched generation observation is rejected/ignored and never applied to a newer job.
- **Retained resources:** Until proof: source staging, destination owner/buffer, leases/retentions and charges remain. Failed safety state may retain resources until process exit per provider guarantee.
- **Accounting effects:** Completion marker changes only on proof. Failed-retained/quarantined remains charged. Release-pending/destroyed observation is separate from transfer completion; do not conflate transfer Completed with Released.
- **Backpressure behavior:** Bounded polling/waits or completion queue; backlog does not authorize early reuse. If completion is delayed, scheduler keeps job in-flight and can throttle admissions.
- **Observability requirements:** Job/context/resource generation in every observation, repeated-query idempotence, pending duration/wait timeout, terminal classification, retained lease/retention counts, failure/safety/quarantine observation and provider error class.

### Stage 9 — Resource publication/binding

- **Responsible layer:** Shared boundary: RAMforge publication/admission policy decides whether the resource is eligible/needed and owns cache/window metadata; forgeCORE performs native validation/binding of the exact resource at the safe mutation boundary and owns binding generation/rollback guarantees.
- **Inputs → outputs:** Completed validated destination resource/owner, model/context/device generation, binding target/tensor/expert and expected binding generation, no conflicting jobs → published native binding/publication record with exact binding/resource generations, or typed rejection. Publication is a metadata/control transition, not a data copy.
- **Ownership before → after:** Before: RAMforge owns device reservation/owner/policy metadata; forgeCORE owns native resource/view identity. After: RAMforge owns the published cache/residency metadata and charge; forgeCORE owns native binding state/generation and continues to own native resource lifetime; destination remains retained until release.
- **Required preconditions:** Proven transfer completion; validated destination bytes/layout; target context is the single active/in-flight owner; exact resource/binding generation expectations; no conflicting read/write lease or pending mutation; runtime/context/device healthy; no excluded paged-KV/generic memory path. Binding group atomicity limits (`FC-STAB-D03`) must be respected by serializing on owner thread.
- **Completion condition:** Native binding/publication succeeds with returned binding generation and exact resource identity; resource becomes eligible for intended compute only after this record exists. If an existing binding is replaced, the contract defines atomic/rollback behavior at the safe owner boundary.
- **Failure outcomes:** Stale generation, conflict/busy, validation failure, native bind failure/panic, thread/context violation or quarantine → publication rejected; prior known binding must remain intact or be proven rolled back per provider guarantee; uncertain failure retains prior/new resources fail-closed and blocks further publication; failed job destination never becomes consumable.
- **Retained resources:** On success, destination remains retained/charged as published/resident; source staging may be released if no native access remains. On failure, destination/owner + any prior binding resources remain until rollback/quiescence is proven; no reuse/free on uncertain rollback.
- **Accounting effects:** Device bytes move to Committed/resident policy accounting when the ledger/native owner relationship is established; publication/completion never implies release. Host staging charge is released only after its native access proof. Host and device counters remain separate.
- **Backpressure behavior:** Publication obeys single-owner mutation ordering; pending transfer jobs targeting the same tensor/window/context block conflicting publications. No concurrent cross-thread group mutation.
- **Observability requirements:** Publication decision, target/context/resource/binding generations, previous/new binding outcome, rollback status, conflict/stale rejection, resident bytes and charge state; no fabricated binding when native call fails.

### Stage 10 — Consumption by inference

- **Responsible layer:** forgeCORE native execution owns consuming bound resources and its native consumption/fallback observations; RAMforge owns execution admission/scheduling, placement policy and diagnostics interpretation.
- **Inputs → outputs:** Published binding set for the required layer/expert selection, decode/inference request, model/context generation and dependency/readiness state → native compute consumes bound external resources directly (or explicitly documented native model-storage fallback for unbound slots); outputs tokens/logits plus native consumption/fallback observations and completion/failure status.
- **Ownership before → after:** RAMforge retains cache/policy/budget ownership and must not evict/release the resource while consumed; forgeCORE retains native resource/binding lifetime and operation leases/retention until compute completion; ownership does not change to inference caller.
- **Required preconditions:** Required resources are published for the exact current model/context/resource/binding generation; execution context/device is operational and sole-owner mutation rule satisfied; no required dependency still Pending; needed execution leases/retention are acquired by the native provider; fallback is only the documented native fallback for unbound slots, not hidden CPU substitution for a promised GPU path.
- **Completion condition:** Native execution step completes and its completion is observed/synchronized per existing inference contract; consumption counters/fallback observations are truthful for the executed path. Compute consumption does not itself release buffers; release remains Stage 11 policy.
- **Failure outcomes:** Native compute error/quarantine/context failure → fail closed, retain any potentially accessed resources, propagate typed/observable failure; missing/unready dependency should prevent admission or follow explicit documented fallback policy, never silently consume partial data. Stale binding/generation fails before native mutation where provider validates.
- **Retained resources:** All consumed/published resources and leases remain until compute completion is proven; failure retains/quarantines resources/budgets per provider and RAMforge fail-closed policy.
- **Accounting effects:** Resource bytes remain Committed/resident and charged while resident; native consumption counters increment according to provider semantics (future contract must define completion-time facts; current async submission-time counters are not assumed for admission). `copied_bytes`/fallback counters are observations, not RAMforge budget releases.
- **Backpressure behavior:** Compute scheduling is gated by resource readiness and device/runtime health; no hidden overlap claim if dependencies are pending. Single active execution context; outstanding compute limits defer additional work.
- **Observability requirements:** Execution/context generation, binding/resource generation usage, native consume/fallback counts and bytes, copied bytes (zero vs staging distinction), cache hit/miss, execution completion/timing classes, and any quarantine/failure observation. Evidence must distinguish measured overlap from raw timing observations.

### Stage 11 — Release, eviction and reuse

- **Responsible layer:** RAMforge policy decides eviction/release and owns budget finalization/metadata; forgeCORE executes native release/retirement, retains payload while operations/leases/tensors remain, and reports exact release completion.
- **Inputs → outputs:** Eviction/release request for a specific resource/owner generation under pressure, policy replacement or model lifecycle, plus native lease/operation/retention observations → logical retirement/unbind request, exact release-completion observation and eventual Destroyed/Failed state; on proof, RAMforge finalizes ledger and returns resource/staging capacity to free pool.
- **Ownership before → after:** Before: RAMforge owns charge/owner/cache metadata; forgeCORE owns native resource/payload. On release request, logical binding/registry ownership is retired as defined, but native payload/owner remains until outstanding references prove gone. After Destroyed/quiescent proof, RAMforge finalizes charge and may reuse host buffer/device capacity only as a new allocation with new identity.
- **Required preconditions:** No active publication/consumption requiring the resource; eviction candidate is actually free of conflicting jobs; exact resource/owner generation; release is requested only through provider contract; no pending mutation/publication on same target; budget/owner metadata consistent.
- **Completion condition:** Provider reports exact-generation native destruction/quiescence (no outstanding operations/read/write leases/retained references) and RAMforge verifies owner views/accounting. Logical release request or deferred flag alone is not completion.
- **Failure outcomes:** Release refused/busy, failed completion, failed budget finalization, owner not quiescent or safety quarantine → keep pending-release/owner/charge and surface error; do not reuse or finalize. Failed entry remains tracked and non-wedging for unrelated entries where possible; require cleanup/restart policy. No silent retry that loses ownership.
- **Retained resources:** Pending release retains native buffer/payload/owner handle and budget charge; failed release retains/quarantines resources and charges; native safety latch may retain until process exit.
- **Accounting effects:** Device/host: Release requested transitions ledger charge to PendingRelease (still charged) while native access/retention remains; only verified destruction/quiescence finalizes/releases bytes. Cancellation-unsupported/pending transfer retains In-flight/charge. Quarantined bytes stay charged and shown separately; never appear free/reusable.
- **Backpressure behavior:** Pending release consumes capacity and blocks reuse until proven; admission excludes it. Deterministic bounded eviction policy must leave pinned/in-flight/quarantined entries untouched and must not evict a resource merely to satisfy a transfer already relying on it.
- **Observability requirements:** Release request/completion state per exact generation, outstanding operations/read/write leases/retained refs, pending-release counts/bytes, finalization result/errors, eviction candidate/decision, reuse/allocation generation and quarantined residue.

### Stage 12 — Error recovery and shutdown

- **Responsible layer:** Shared boundary: RAMforge service/supervisor owns admission stop, drain coordination, operator diagnostics, retry/restart policy and service state; forgeCORE owns native failure detection/quarantine, retention, runtime shutdown refusal/drain preconditions and process-safety latch.
- **Inputs → outputs:** Current job/admission/lease/budget state, operational state and native safety observations, shutdown/drain request with bounded timeout policy → no-new-work state, cancellation/completion requests where supported, drained/terminal job statuses, released proofs for quiescent resources, cleanup/shutdown report and explicit retained/quarantined list with next action.
- **Ownership before → after:** Before shutdown, RAMforge and forgeCORE retain resources per active jobs/owners. During drain, ownership is not released early; no new reservations/publications are created. After clean proof, all quiescent resources/charges are released and native runtime may shut down. If unproven/quarantined, ownership remains retained (possibly process-exit only) and service reports restart-required/failed.
- **Required preconditions:** Admission stopped before drain begins; no persisted/child worker can bypass single-writer/journal ownership; drain request has an explicit timeout and policy; cancellation support is checked per operation class; native cleanup only attempted in healthy or explicitly permitted states.
- **Completion condition:** All active/pending jobs are terminal with completion proofs or explicit fail-closed retained classifications; all safe resources/changes are finalized; native runtime shutdown succeeds when required; report is emitted. On timeout/quarantine, completion condition is an explicit fail-closed/restart-required outcome, not fake clean shutdown.
- **Failure outcomes:** Pending cancellation unsupported/not complete, cleanup/budget finalization failure, native shutdown refusal/failure, device/context loss or hardware fatal abort → remain failed/degraded/draining with retained resources, no free/reuse; process restart required where provider safety latch/quarantine or fatal native condition applies. No in-process device reset/recovery claim. Unknown jobs are never replayed after restart.
- **Retained resources:** Any operation/source/destination/owner/lease not proven quiescent remains retained/quarantined; failed cleanup charges stay held and visible; quarantined resources are not reclaimed by wrapper Drop/shutdown.
- **Accounting effects:** No accounting release except on proof; pending/failed/quarantined bytes stay charged and separately visible; clean resources finalize exactly once. Shutdown report distinguishes retained vs released, host vs device.
- **Backpressure behavior:** Admission refuses new work when draining/failed/quarantined; drain timeout leaves remaining work explicitly blocked; bounded queue rejects/retains new requests rather than reopening admission during cleanup. Existing fail-closed operational states are not weakened.
- **Observability requirements:** Service/operational state and transitions, admission-stop timestamp, per-job terminal/pending status, retained counts/bytes/reasons, drain timeout/outcome, native safety/quarantine observations, shutdown result and operator next action (retry cleanup vs process restart). Bounded histories.

## 6. Admission and budget model

### 6.1 Byte/accounting dimensions (must not be conflated)

| Concept | Domain | Definition / transition point | Must not be confused with |
|---|---|---|---|
| **Requested bytes** | Host and/or device as applicable | Logical demand length from model slice/target plan before reservation. | Reserved, allocated, completed. |
| **Reserved bytes** | Separate host/device ledgers | Ledger charge held to guarantee capacity; may exist before physical allocation. | Physical memory, transfer completion. |
| **Allocated bytes** | Host/device resource owner | Physical/logical buffer/resource backs the charge (Pinned host staging or native device allocation/owner). | Committed policy state, completed transfer. |
| **Committed bytes** | RAMforge ledger/policy | Resource owner/resident backing recognized under RAMforge ledger (device ledger Reserved→Committed; host resident charges remain held). | Transfer completion, publication, consumption. |
| **In-flight bytes** | Per job/domain | Native/host work is submitted/pending or access is still possible and not proven complete; can coexist with allocated/committed charge. | Completed bytes, released bytes. |
| **Completed bytes** | Per job/transfer | Actual transfer/read bytes for which completion proof/observation was obtained (or explicit partial amount on failed classification). | Released bytes, committed bytes, consumed bytes. |
| **Released bytes** | Per ledger/domain | Charge/capacity finalized/reusable after native destruction/quiescence proof and ledger finalize. | Logical release request, pending release. |
| **Quarantined bytes** | Per domain/resource | Bytes retained because ownership/completion/failure is uncertain or native safety latch applies; remain charged, non-reusable. | Free bytes, released bytes, failed-only without retention. |

Additional distinctions:
- **Pending-release bytes** are a ledger state (still charged, not yet Released). They are included in used/capacity pressure and excluded from immediately available capacity.
- **Host vs device** counts are separate authorities; no combined host+device total is presented as a physical capacity. Native model/context/compute allocations outside RAMforge ledgers remain outside these totals.
- **Submitted** bytes/operation are an event/progress marker, not completion proof. Native consumption counters and fallback counters are observability facts, not budget transitions.

### 6.2 Admission behavior matrix

| Condition | Admission decision and accounting behavior | Resource/queue behavior |
|---|---|---|
| **Host capacity insufficient** | Reject/defer before host allocation; no host charge retained; record reason. | Demand may wait bounded; speculative hint dropped/canceled. |
| **Device capacity insufficient** | Reject/defer before native allocation; no device charge retained; pending-release/quarantined bytes excluded from available. | No victim eviction of pinned/pending/unproven resources; eligible eviction policy may run only on proven evictable entries in a separate policy step. |
| **Transfer already in flight** | Do not count job as Completed/Released; keep in-flight and charge; allow only bounded additional jobs within budgets. | Completion observation pending; same destination/publication blocked by conflict. |
| **Source unavailable/changed** | Reject/defer before device work; no device allocation. Any already allocated host staging follows cleanup/admission policy. | Retry is a new evaluation/identity; no partial bytes published. |
| **Destination becomes unavailable** (device runtime busy/quarantined/failed or binder invalid) | Stop admission for affected target/scope; existing reservation/resource remains charged until proven cleanup; no publication. | Fail closed; if native failure/quarantine occurred, retain and require cleanup/restart policy. |
| **Cancellation pending** | No early release/reuse; bytes/charge remain in-flight/retained; if provider says cancellation unsupported, job stays pending/retained. | Only policy cancellation of not-yet-submitted work can complete cleanly; in-flight cancellation requires future provider proof. |
| **Completion delayed / wait timeout** | Job remains In-flight, source/destination/charge retained; no fake completion; admission may throttle. | Explicit pending/not-ready status; caller may continue unrelated safe compute but cannot reuse targets. |
| **Resource cannot safely be released** | Keep PendingRelease/Quarantined charge and owner/metadata; surface error; no finalize/reuse. | Block reuse; drain/cleanup retry or process restart; no silent drop. |

## 7. Scheduling and backpressure policy (proposed)

1. **Demand-driven priority:** Foreground actual routed demand has priority over speculative prefetch hints. Priority reflects layer criticality, request age, bounded deadline/urgency and whether compute is waiting; aging raises queued demand to prevent starvation.
2. **Bounded admission:** Configured job-count, per-priority byte, host-staging, device-reservation and per-device in-flight limits. Admission checks capacity before creating resources; completion backlog/queue depth produces explicit backpressure, not unbounded growth.
3. **Coalescing:** Duplicate requests for the same model/context/resource generation and compatible staging/destination key may coalesce onto one job with multiple waiters/demand records. Coalescing must revalidate generation/model identity and must not let a speculative job's policy prevent a foreground demand from being admitted/upgraded. A different generation/target/priority policy outcome is a distinct job.
4. **Priority/supersession:** Queued speculative work may be canceled/superseded when demand pressure rises or demand itself is obsolete. Submitted native work cannot assume in-flight cancellation; superseded status becomes effective only after proven completion/failure and its result is not published as valid for a superseded generation. Stale demand/context generation never cancels or frees an in-flight owner unsafely.
5. **Reservations vs eviction:** Eviction is a separate policy step over verified free/pending candidates. A job never relies on evicting an in-flight/unproven resource to satisfy its own admission; only proven free capacity is usable. Pinned/consumed resources are not evictable.
6. **Failure/recovery:** Pre-submission failure releases clean resources/charges and may schedule a new job with new identity after revalidation. Post-submission uncertainty fails closed, retains resources and blocks affected scope; no in-place automatic retry/replay. After cleanup and healthy state proof, retry is a new job.
7. **Bounds/history:** Bounded job records, queues, completion observations and diagnostic history; exhaustion produces backpressure/eviction of terminal history (not active ownership) and explicit error/diagnostic limits.

## 8. SSD → RAM staging policy (proposed)

- **Source lifetime:** RAMforge model identity/mapping/generation must remain current through read and validation; candidate file ranges derive from validated metadata and are immutable for the job. Source replacement/model unload invalidates new reads; in-flight host reads are waited/settled before buffer reuse.
- **Staging ownership:** RAMforge allocates/reserves bounded pinned staging before read; existing read worker writes under exclusive ownership; the buffer is not freed/returned to pool while any host read or future native DMA could access it.
- **Read completion vs validation:** Host read completion only means bytes were read; validation checks expected lengths, model/slice/dtype/geometry/placement and partial-read absence before device admission.
- **Partial-read behavior:** Any short/partial read is invalid; it never becomes validated-ready. Output may report observed bytes for diagnostics; cleanup is safe only after read worker termination is proven; otherwise fail closed.
- **Failure retention/retry:** Clear host-side read failure releases buffer/charge after proven stop; uncertain worker failure retains buffer/charge and blocks pool reuse. Retry is a new job/read after validation.
- **Interaction with existing staging:** The proposal reuses existing bounded pinned pool, read concurrency/outstanding-byte limit, read grouping and staged-layer ownership/cleanup lessons; it does not change current synchronous/callback paths. Existing deferred P2 staging issues (`RF-D02` checked arithmetic/outstanding-limit semantics) and source datasource safety (`RF-D03`) must be addressed or explicitly constrained before implementation relies on arbitrary/large metadata.

## 9. RAM → VRAM transfer policy (proposed)

- **Device admission:** RAMforge reserves device budget and authorizes only targets with healthy runtime/device, no quarantine, supported exact geometry/dtype/alignment and no conflicting lease/job. ForgeCORE revalidates native preconditions at allocation/submission.
- **Ownership:** ForgeCORE owns native allocations/views/identities/leases/fencing; RAMforge owns budget reservation, source staging owner, destination policy metadata and owner handles it must hold until proof. RAMforge cannot independently guarantee native synchronization or device-memory lifetime; the shared contract must expose retention/completion guarantees.
- **Submission/completion:** Submission is performed at the native boundary with exact source/destination device/range validation and an owned/leased source lifetime. Completion requires a targeted native completion proof; timeouts remain pending; failed/partial transfers never publish.
- **Publication/reuse:** Publication/binding occurs only after transfer completion + validation at the single-owner mutation boundary. Reuse/eviction only after native release proof/quiescence; source staging released only after no native read/DMA can access it. Eviction eligibility excludes published/in-flight/pending/quarantined resources.
- **Failure/device shutdown:** Post-submission failure retains/quarantines host/device buffers/leases/charges; shutdown stops admission, drains only what can be proven and refuses/fails closed on unresolved resources. No in-process device reset/recovery is assumed.

## 10. Runtime integration boundaries (proposed)

| Integration point | Proposed RAMforge behavior | Guardrails / known gaps |
|---|---|---|
| Existing expert cache | Use it as host cache/pin policy foundation; reuse tokens/pin counts/budget authority for SSD→RAM slices; do not double-charge or bypass cache eviction invariants. | Deferred `RF-D01` prefetch capacity/pin/cleanup gaps must be fixed before concurrent speculative/async cache mutation. |
| Expert binding/generation | Route all publication/rebinding through single owner context; track exact model/context/resource/binding generations; reject stale observations. | No concurrent cross-thread group mutation (`FC-STAB-D03`); no atomic multi-resource group assumption. |
| Runtime supervisor/journal | Stop admission/drain via supervisor/operational policy; preserve single-writer lock and journal invariants; do not persist/replay unknown async jobs across restart. | Any durable job metadata proposal must not bypass `JournalLock`; interrupted/unproven jobs classify unknown/failed and require new identity after restart. |
| Drain/shutdown | Stop admissions first, settle/cancel policy per support, wait/prove completions, release only proven resources, report retained/quarantined list. | Provider cleanup/teardown fixes at forgeCORE `635cc40` are not in RAMforge pin `55166f9`; provider adoption prerequisite. |
| Model lifecycle | Model load/open sets generation; model unload/close refuses new jobs, aborts/drains active model-owned staging/context paths, waits or fails closed; no background job holds stale model owners without visible retention. | Context teardown fail-closed/staging retention provider fixes not in current pin. |
| Inference demand | Actual routed selection drives foreground demand; placement policy distinguishes GPU-bound vs CPU fallback; hints are optional and never presented as actual demand. | Existing callback is synchronous; no overlapped scheduler contract; fallback counters cover routed slots only, not dense/shared/MTP coverage. |
| Existing paged-KV/COW paths | Preserve existing synchronous paged-KV/COW behavior and fail-closed guards outside the async pipeline. | **Explicit initial async-pipeline exclusions:** populated model-level GPU paged-KV fork (`D01`/`XR-02`), generic `Context::memory()` mutation during active GPU paged-KV (`D02`), concurrent group atomicity (`D03`), paged-KV COW byte-level spare rollback dependence (`D08`). Any inclusion requires provider contract/evidence first. |

## 11. Cross-references

- Lifecycle states/transitions/retention: [`TRANSFER_LIFECYCLE.md`](TRANSFER_LIFECYCLE.md)
- Boundary and questions: [`RAMFORGE_FORGECORE_BOUNDARY.md`](RAMFORGE_FORGECORE_BOUNDARY.md), [`OPEN_ARCHITECTURE_QUESTIONS.md`](OPEN_ARCHITECTURE_QUESTIONS.md)
- Provider baseline recommendation: [`PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md)
- Future phases/gates: [`IMPLEMENTATION_PHASE_PLAN.md`](IMPLEMENTATION_PHASE_PLAN.md)
- Evidence and validation: [`DESIGN_EVIDENCE_INDEX.md`](DESIGN_EVIDENCE_INDEX.md), [`results/DESIGN_RESULTS.md`](results/DESIGN_RESULTS.md)

## 12. Explicit non-claims

No async pipeline, scheduler, prefetch engine, transfer job/queue, public API/ABI or runtime behavior is implemented or authorized. No overlap, throughput, latency, device-loss recovery, in-flight cancellation, populated paged-KV fork, generic memory surgery or production-ready claim is made. Existing evidence does not establish concurrent hardware failure injection, live cancellation, non-validated dtype parity, multi-context/thread mutation or manual validation; manual validation is **NOT TESTED**.
