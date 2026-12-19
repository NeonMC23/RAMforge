# Minimum Conceptual Contract for a Future Asynchronous SSD → RAM → VRAM Expert Pipeline

**Status:** **PROPOSAL ONLY — not an implemented contract, not an API specification, not an ABI proposal.** No source, type name, signature, field layout, struct, enum discriminant, C symbol or wire format is defined here. No implementation is authorized by this document.  
**Basis:** reconciled RAMforge `061bdf69373f51c9f46f72695ea3ef3fbd62e0bc` (pin `55166f98...`) and forgeCORE public `635cc40de1f7661694439f9933b3e6122aa7c35c` (see [`RECONCILIATION_REPORT.md`](RECONCILIATION_REPORT.md), [`CONTRACT_RECONCILIATION.md`](CONTRACT_RECONCILIATION.md), [`UNRESOLVED_ISSUES_REGISTER.md`](UNRESOLVED_ISSUES_REGISTER.md)).  
**Manual validation:** **NOT TESTED**.

## 1. Purpose and scope

The future asynchronous subsystem should let a runtime propose, observe, and retire background **storage → host staging → device expert-data transfers** while decode/compute can continue safely on layers/windows not yet consuming those bytes. The current synchronous callback contract (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`) and the R13 async execution foundation (`GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`) are inputs, not the new job contract:

- callback demand performs synchronous upload/bind/release on the decode thread;
- R13 provides async native operations with leases/completion fences, but no in-flight cancellation, no general host-staged transfer job with owned pinning lifetime across decode steps, and no scheduler/backpressure policy;
- RAMforge host staging reads files into RAM and submits staged H2D batches, but has no integrated SSD→RAM→VRAM expert job scheduler or overlap protocol;
- no existing contract provides multi-stream/multi-thread expert mutation atomicity, completion-time async counters, or device-loss recovery.

**Initial scope assumption for this proposal:** single process, single device/context owner thread, single active execution context for mutation, no populated model-level paged-KV fork or generic `Context::memory()` surgery, no paged-KV COW byte-level rollback requirement, no concurrent cross-thread group mutation, no in-process device reset/recovery. Any widening requires the corresponding prerequisites in the register.

## 2. Conceptual responsibilities and ownership split

| Concept / responsibility | RAMforge (policy/orchestration) | forgeCORE (native resource/synchronization) | Shared contract boundary (versioned, mutually specified) |
|---|---|---|---|
| Job identity and generation | Names/allocates job ids under its scheduler epoch; maps jobs to requests/experts/layers; persists/observes policy state | Binds job handles to exact native resource `(id,generation)` identity; rejects stale/reused identities; tracks release completion exact-generation | Job identity namespace/generation semantics; what uniqueness means across process/context/recovery |
| Source / destination ownership | Chooses model artifact, file ranges, cached expert slices; owns host RAM staging pool/budget and admission; owns device budget reservation policy | Owns native device allocations/views/buffers, pinning/registration, device memory handles, validation, stream/event primitives | Ownership handoff: who owns source bytes at submission; who owns host staging buffer and when it may be reused; destination/device buffer ownership and release rules |
| Transfer mechanics | Decides priority, permission for overlap, whether a layer may execute, backpressure/drop/eviction policy | Submits/queues native H2D transfer on correctly ordered streams, validates bounds/device/runtime/format, exposes targeted completion primitive | What transfer completion proves (DMA visibility, not compute consumption); ordering guarantees relative to kernels; no hidden global sync |
| Job states | Observes states and schedules; decides retry/abort/policy outcome; records diagnostics | Reports native submission/completion/failure truth; retains resources while not proven quiescent | Explicit state model, transitions, terminal states, fail-closed behavior, idempotent observation |
| Leases / lifetime | Holds RAMforge logical reservations/pins/cache refs; never frees resources before proof | Native resource leases/operation tokens/retentions that prevent destruction/eviction until completion/failure drain | Mapping from job lifetime to native lease/resource reference lifetime; keepalive across async interval; cleanup ordering |
| Cancellation | Requests cancellation per policy; may stop scheduling; does not assume immediate native stop | Defines whether cancellation is supported for each operation class; preserves ownership when cancellation unsupported or incomplete; reports final disposition | Cancellation-request vs cancellation-completion states; allowed access after request; retention until proven quiescent or fail-closed terminal |
| Errors / partial transfer | Converts errors to service admission/retry/fail-closed decisions; exposes operator diagnostics; keeps budget fail-closed | Returns typed errors; identifies partial/unknown device state; quarantines/retains unproven ownership | Error classes and propagation; no fabricated success; partial-transfer semantics (what is valid, what must be discarded/quarantined) |
| Accounting | Owns host/device budgets and admission; distinguishes requested, reserved, submitted, in-flight, completed, released, cancelled, failed | Reports native allocation/consumption truth and completion-fence observations; completion-time counters if provided | Per-job/byte lifecycle definitions; exact point each accounting state changes; counters distinguish states and never conflate submission with completion |
| Backpressure / capacity | Owns queue depth/byte limits, priority/aging, admission/rejection, prefetch policy, eviction | Rejects native operations when device/runtime capacity/quarantine prevents safe submission; exposes no false capacity | Observable capacity/backpressure signals; behaviour when host/device pools exhausted; no deadlock/progress guarantees without policy |
| Drain / shutdown | Stops admitting, waits/drains in-flight work to bounded term, releases policy/ledger; requests native shutdown when quiescent | Fails closed on active jobs/quarantine; refuses shutdown while retentions/operations unresolved; retains resources on unproven state | Which component initiates drain, timeout semantics, state observable during drain, what remains after failure |
| Device/context loss | Declares fail-stop/service state, refuses further overlap, reports diagnostics, requires process restart if native safety latch set | Detects/records native failure/quarantine; never frees uncertain memory; marks terminal safety state | Recovery requirement classification (retryable vs process restart), unrecoverable resource ownership, no in-process reset claim |
| Observability | Bounded history/counters for jobs, bytes, waits, failures, overlap, budgets, decisions; operator status | Native observations: resource state, lease counts, completion/error state, targeted timings; safety/quarantine state | Minimum observable fields/events and bounded retention; evidence classifications; no hidden copies/syncs |
| Versioning/compatibility | Negotiates supported contract version; refuses unsupported versions; policy independent | Exposes additive versioned safe contract; preserves prior versions; validates ABI/API compatibility | Version identification/negotiation, additive evolution rules, deprecated/unsupported behavior, migration/compat notes |

## 3. Minimum conceptual job model

### 3.1 Job identity and generation

Every transfer job needs:

- A **stable job identity** unique within a scheduler/runtime epoch (not necessarily a global persistent ID; restart semantics must be stated).
- A **generation/revision token** for the job and for referenced resources: job handle invalidation if reused; resource `(id,generation)` identity exact (nonzero); binding/execution generation checked where mutations occur; stale handles rejected without side effects.
- An **epoch/context identity** tying job completion to a specific model/context/runtime incarnation so a completion from an older context/generation cannot be applied to a newer one.
- Explicit **recovery eligibility**: jobs surviving restart are not replayed unless operation is idempotent and explicitly authorized; interrupted jobs classify as unknown/failed, not retried implicitly (consistent with RAMforge supervisor policy).

### 3.2 Source and destination ownership

At submission the contract must make explicit:

- **Source:** host file-backed model ranges chosen by RAMforge; ownership of model mapping/descriptor stays with RAMforge/caller; source data must remain immutable/valid until transfer is proven complete or job aborted with source retained/discarded safely.
- **Host staging:** RAMforge owns pinned host staging allocation/pool and host budget charge. The job must either own a transferable buffer reference or the contract must expose a host-staging lease/lifetime guarantee such that the source cannot be reused/freed while DMA may still read it. A raw borrowed slice is insufficient for asynchronous retention unless the caller is required to block until completion.
- **Device destination:** forgeCORE owns native device allocation/views/buffer identity and validates destination size/device/alignment/ownership. RAMforge owns device budget reservation and pool/admission metadata. The destination must not be published as consumable until completion and must not be freed/reused until completion proof or fail-closed quarantine.
- **Publication:** a separate publication/visibility step or explicit guarantee must state when compute may consume destination bytes (expert binding/window installation) and whether publication is allowed only after completion proof and quiescent ownership.
- **No hidden copy:** transfer must state actual transferred bytes and whether native consumption copies bytes; diagnostics distinguish host staging bytes, DMA bytes, copied bytes and resident bytes.

### 3.3 Submission and completion states

Conceptual lifecycle (names are descriptive only; no API design implied):

1. **Prepared/Admitted** (policy may still reject; no native transfer started).
2. **Submitted/Pending** (native work accepted; source/destination retained; completion not proven).
3. **Completed** (targeted completion proof; transfer visible for intended ordering; retentions may be released to next phase, but device bytes owned/published according to policy).
4. **Failed-Retained** (failure observed; resource ownership not proven quiescent; retentions kept/quarantined; no reuse/free).
5. **CancelRequested** (only if confirmation/state semantics defined; not equivalent to Cancelled).
6. **Cancelled** (only after proof no native access remains and ownership transfer/cleanup completed; otherwise cancellation remains pending/fail-closed).
7. **Drained/Retired** (terminal observation/accounting; no hidden native access; resources released or quarantined per contract).

State transition rules must specify: exactly-once terminal transition; idempotent observation after terminal state; what states are observable by policy/operator; what happens on timeout (still pending, not silently complete); what evidence proves completion (targeted fence/event ordering, not merely queue submission). The contract should distinguish *job terminal state* from *native resource release* and *resource physical destruction*; these may occur at different times.

### 3.4 Completion observation, retries and multiple observations

- Completion must be safely observable repeatedly or via an explicit terminal snapshot; repeated queries must not double-release or mutate accounting.
- Completion must carry the job/context/resource generation and distinguish completed vs failed-retained vs cancelled.
- Wait/timeout must not fabricate completion; timeout leaves job pending or reports explicit not-ready state.
- No implicit retry of an unknown/failed asynchronous transfer; a retry is a new job with new identity, explicit accounting, and only after source/destination state is proven safe.
- Completion proof must include enough ordering information for the scheduler to know compute may consume destination; it need not force a global device/backend synchronize.

### 3.5 Leases and concurrent use

- At submission, the contract must establish an operation lease (or equivalent native lifetime guarantee) over destination resources (and host staging if native retains it) that prevents eviction/release/destruction while the job is active. RAMforge must hold its logical reservation/pins and policy metadata for the same interval.
- Source host mapping/descriptor and pinned staging must remain valid for the transfer duration; if the source is a file mapping, the mapping's lifetime must not require copying the entire model; if page release/eviction can invalidate mapped pages while DMA reads them, that interaction must be specified and fail-closed.
- Read/write lease conflicts must be explicit: a destination under pending write transfer cannot be concurrently read/consumed/bound; a source being consumed by compute cannot be evicted/released; a shared-read resource can have multiple readers only if provider guarantees remain satisfied.
- Group binding/replacement must be defined relative to pending jobs: initial scope serializes all group mutation to the owner/decode thread and forbids concurrent mutation while a job targets that tensor/window. No native single-call group transaction is assumed until D03 is resolved.
- Across multiple contexts/threads: not supported initially; contract must state single-owner context/thread rule and reject violations safely.

### 3.6 Cancellation request vs completion

- The contract must distinguish **request** from **completion** and state per operation class whether cancellation is supported.
- If native cancellation is unsupported (current CUDA in-flight behavior), a cancellation request must be explicitly reported as unsupported/not completed while the job remains pending and retains source/destination/leases until normal completion or failure; the scheduler must not free/reuse the destination or publish it.
- If cancellation is supported for a future transfer primitive, cancellation completion must prove no further source read or destination write remains (or that quarantined buffers will never be reused/freed), with ownership outcome (destination discarded/quarantined vs reusable) and accounting transitions explicit.
- Cancellation must not lead to partial bytes being treated as complete; partial transfer destinations remain unpublished/unsafe until overwritten or destroyed.

### 3.7 Error propagation and partial transfer

- Errors need stable classes: invalid argument/validation, stale generation, busy/conflict, capacity/budget, native/backend failure, unsupported/cancellation-unsupported, shutdown/quarantine, unknown/uncertain.
- The contract must say which errors occur before any native side effect (safe to roll back allocation) and which occur after submission/partial copy (destination/source state uncertain; retain/quarantine fail-closed).
- Partial transfer semantics: a partially written destination is not valid model data; it must never be published/bound for compute. Its memory must remain tracked until safely discarded/reused after transport status is resolved; no "best effort" completion.
- Failure during upload after some earlier successful block copies in a multi-block operation must state whether destination bytes are rolled back or marked scratch (current COW D08 says mapping not published but spare bytes may be modified); consumers must not rely on untouched spares unless contract adds byte rollback.

### 3.8 Rollback and resource retention

- Pre-submission validation/allocation failures must release reservations/buffers cleanly (no leaked host/device budget or native handles).
- Post-submission failure must retain or quarantine source/destination/leases according to certainty: never free memory that native work may still use. Fail-closed retention is acceptable and must remain observable/diagnosable; in-process recovery from uncertain GPU state is not promised unless explicitly specified and validated.
- Failed release/completion observations must remain tracked; a failed entry must not wedge unrelated entries or be silently dropped (RAMforge F-010/F-021 owner-side tracking; provider failed/quarantine semantics).
- Publication/commit must be transactional at the metadata/publication boundary: a failed job never publishes partial destination; ownership rollback to pre-job policy state documented.
- On context teardown/shutdown, pending jobs must be synchronously drained or fail-closed retained; provider native teardown ordering/keepalive fixes must be adopted before this guarantee is claimed.

### 3.9 Memory accounting and budgets

The contract must define separate, non-interchangeable states for both host and device domains:

- **Requested** (policy request/descriptor length; no reservation yet).
- **Reserved** (budget ledger charge exists; capacity admitted; maybe no native allocation yet).
- **Submitted/Native in-flight** (native operation queued; bytes retained/in use; not yet proven complete).
- **Completed (transfer proven)** (completion observed; bytes visible for consumption; still may be resident/charged according to policy).
- **Published/consumed** (policy has made it usable; native consumption counters/observation independent; not the same as job completion).
- **Release requested/pending** (logical release requested; resource/charge still held until native destruction/quiescence proof).
- **Released** (native resource destroyed/quiescent and RAMforge budget/ledger finalized).
- **Cancelled/Failed-retained** (distinct terminal/retained states; bytes remain charged if uncertain).

Accounting rules:

- RAMforge owns host/device budget ledgers and must never release a charge before its defined release proof; forgeCORE owns native resource facts and must not report destroyed/freed before proven.
- Every job should have attributable byte counters and state timestamps/counters (submitted/completed/failed/cancelled/retained) and bounded history.
- Provider completion-time native counters are required before using provider consumption counters for admission/quarantine scheduling; otherwise use completion fences and RAMforge's own job ledger, explicitly noted.
- Counters must state their scope (per job/window/session/model-lifetime), whether cumulative/saturating/checked, and reset/close behavior.
- Double accounting or cross-domain aggregation (host + device into one physical cap) must be avoided or explicitly defined as separate metrics.

### 3.10 Backpressure and capacity

- The shared boundary must expose safe signals or failure classes for: queue depth/job count limits, host staging bytes/pool exhaustion, device memory budget/headroom exhaustion, native runtime busy/quarantine/shutdown, and transfer completion backlog.
- RAMforge policy owns admission, priority/aging, prefetch level, rejection/eviction decisions, and whether partial layers may execute while their expert transfer is pending.
- Contract must specify that a rejected/admission-denied job has no partial native allocation unless explicitly reserved/rolled back; backpressure must not deadlock drain/shutdown.
- No concurrency/throughput guarantee is implied by contract; progress/liveness assumptions require explicit policy/test evidence.

### 3.11 Drain and shutdown

- RAMforge first stops admitting new jobs and transitions scheduler/service state to draining; it may request cancellation/completion according to policy, but must wait for each job completion proof or terminal fail-closed classification.
- forgeCORE must refuse shutdown while active operations/leases/keepalives/quarantine prevent safe drain; `shutdown` drains native streams/contexts as defined, retaining/quarantining unproven state fail-closed.
- Bounded drain timeout semantics: timeout does not authorize freeing resources; clock/service state exposes remaining/pending/failed jobs and budgets.
- After shutdown, no new job can be submitted; any retained/quarantined job/resources are reported with next-action (process restart/manual intervention), not silently cleared.

### 3.12 Device/context loss and recovery

- The contract must identify what happens for native transfer/kernel failure, device lost/reset, context teardown, runtime shutdown and process restart: fail-closed retention/quarantine, terminal process-restart requirement where native safety latch applies, no invented in-process device reset/recovery.
- Partial/unknown failure cannot result in resource reuse or final budget release; diagnostic state must surface retained bytes/resources and whether process restart is required.
- Source file-backed data is not mutated by transfer failure; destination device buffers are quarantined/unpublished as above.
- Recovery test hooks/fault injection must be specified separately from production behavior; unverified native error paths cannot be claimed safe until exercised.

### 3.13 Observability and diagnostics

Minimum conceptual observability (bounded, no unbounded history):

- Job identity/state/context generation, source range/identity summary, destination resource `(id,generation)`, requested/reserved/transferred bytes, submit/complete/fail/cancel times or durations, targeted completion wait duration, error class/detail, retention/quarantine reason.
- Scheduler-level: queue depth, admitted/rejected/completed/failed/cancelled jobs, host/device budget snapshots, pending releases, overlap window counters (if measured) and current policy decision context.
- Native-level: resource observations/leases/active operations, completion state, safety/quarantine state, fallback counts/timings.
- Clear separation between requested/reserved/submitted/completed/released bytes and between source/transfer/compute timing; no performance/overlap claim without measured protocol.
- Bounded history/retention policy for long-running soak; tests for overflow/backpressure of diagnostic buffers.

### 3.14 Versioning and compatibility

- New contract must be an **additive, explicitly versioned contract** separate from synchronous callback and R13 async primitives; consumer advertises/verifies supported version and fails closed on unsupported version.
- Version negotiation/identification must be explicit at boundary; no silent fallback from async contract to synchronous callback or CPU execution that misrepresents placement.
- Additive changes follow forgeCORE API compatibility policy and RAMforge pinned-commit; any ABI/layout/public enum change or semantic-breaking change requires new contract version and coordination.
- Native patch series compatibility: contract implementation must identify required native patch manifest up to date (currently provider main 14 patches/29 files; RAMforge pin 13/29) and verify at build/run; no mixed assumptions.
- Migration/compatibility notes must state old pin/contract behavior, unsupported combinations, and rollout/adoption requirements; no pin change is authorized by this proposal.
- Deprecation/removal requires explicit version transition; historical evidence remains linked to its exact revision.

## 4. State/lifecycle conceptual model

```
Policy (RAMforge)
  admit/reserve (host/device) ──► job identity/generation assigned
        │ reject (no native work)
        ▼
  submit job ──► Submitted/Pending (leases + source/destination retained)
        │                 │
        │                 ├─ completion proof ──► Completed (visible; retentions eligible)
        │                 ├─ failure ──► Failed-Retained (quarantine/unproven; never publish)
        │                 └─ cancel request ──► CancelRequested
        │                                       ├─ supported + proof safe ──► Cancelled (unpublished)
        │                                       └─ unsupported/uncertain ──► Pending or Failed-Retained
        ▼
  scheduler consumes Completed jobs / publishes residency policy
        │
  release request ──► ReleasePending (retain resource+budget)
        │ native destruction/quiescence proof
        ▼
  Released (finalize ledger; bounded history/terminal observation)
```

Proposed invariants (for acceptance criteria, not currently guaranteed):

1. No destination is published/consumed before completion proof; no partial destination is published.
2. No source/destination/lease is freed/reused while native may access it; cancellation without proof remains pending/fail-closed.
3. Completion observation is idempotent and generation/exact-resource bound; stale handles rejected.
4. Every failure classifies pre-side-effect rollback vs post-submission fail-closed retention; no silent loss of charges/resources.
5. Budget accounting states are explicit; release requires native proof; completion-time state is distinct from submission.
6. Single-owner mutation invariant enforced for initial scope; unsupported concurrency rejected safely.
7. Shutdown/drain never frees unresolved resources; device/context loss yields explicit terminal fail-closed state.
8. Contract/version/native manifest compatibility is verified; unsupported combinations fail closed.

## 5. Explicit non-goals / exclusions for initial scope

- No implementation, API/ABI definitions, scheduler algorithm, prefetch predictor or overlap measurement in this proposal.
- No populated model-level GPU paged-KV fork or shared-prefix async pipeline (`D01`/`XR-02`).
- No generic `Context::memory()` mutation while GPU paged-KV active (`D02`).
- No concurrent cross-thread expert group binding/mutation or native single-call group atomicity assumption (`D03`).
- No paged-KV COW byte-level spare-block rollback requirement (`D08`); no broad paged-KV pipeline inclusion until its prerequisites are resolved.
- No multi-device/multi-context/multi-process scheduler, shared stream/event import, raw-FFI consumer support.
- No in-process GPU reset/device-loss recovery; no in-flight CUDA cancellation claim.
- No completion-time counter reliance before `D06` resolution; no provider-main fix assumption on RAMforge's current pin before adoption.
- No model downloads/copies/conversions/relocations, no runtime performance claim, no manual validation claim (`NOT TESTED`).
- No MTP/dense/shared-expert full fallback coverage, non-validated CUDA dtypes/architectures, or quantization parity claims.
