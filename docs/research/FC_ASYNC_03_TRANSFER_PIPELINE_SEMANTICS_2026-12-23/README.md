# FC-ASYNC-03 — Bounded transfer pipeline semantics, failure assurance and RAMforge publication groups

**Campaign:** FC-ASYNC-03 (coordinated forgeCORE provider + RAMforge consumer
campaign; reviewer/consumer record).
**Date:** 2026-12-23.
**Provider baseline:** published forgeCORE
`666ffa94cb2043abd0a2c8a6b218227559b83c01` (provider implementation
`8d7a2c524f08aae9c66061e741daf4ed1f2e5562`; evidence
`666ffa94...`; branch/main publication recorded in §9 and Hub). Provider
contract remains additive `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`; no public
provider API/ABI/contract-version change.
**Native provenance:** upstream llama.cpp/ggml `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` plus manifest
`c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`
(14 patches / 30 files); unchanged from FC-ASYNC-02. Candidate native tree
`/var/tmp/forge-async02-native` installed at canonical sibling
`/home/neon/Documents/CODE LOCAL/forge/native`; CUDA
`libggml-cuda.so.1.3.0` SHA-256
`a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`.
**RAMforge implementation commit:** `c63311d0b6c47cfd0778843ea10c96b27bb04d53`; report/log/index commit
follows on `main` (final HEAD recorded in the RAMforge issue and Project #6).
**Manual validation:** **NOT TESTED**.
**Overlap / prefetch / scheduler / throughput / production readiness:**
**NO-GO** (unchanged; not started).

## 1. Multi-transfer lifecycle and publication model

### 1.1 Ownership and identity

| Fact / decision | Owner | Guarantee in FC-ASYNC-03 |
|---|---|---|
| Provider job identity (`runtime_epoch`, monotonic non-wrapping `job_id`, `job_generation`), source/destination native handle retention and operation read/write refs, provider-owned transfer stream/fence, completion proof, bounded history, completion-time transfer accounting, unresolved-job shutdown latch, process quarantine | **forgeCORE** | Version-1 contract unchanged; identity allocated before retention/submission; submitted accounting recorded only after native submission + fence; post-submit fence/submission uncertainty records coherent `FailedRetained` history/accounting and retains/leaks ownership fail-closed |
| Policy job id/resource id, bounded pending-job and host-staging capacity, per-device `DeviceMemoryBudget` reservation/commit/release, pinned staging/device owner lifetime, completion polling, native registration orchestration, group/progress tracking, publication/discard decisions, fail-closed consumer admission, cleanup coordination | **RAMforge** | Implemented in `CudaExternalExpertManager`: bounded async jobs plus bounded publication groups with explicit state machine, group-aware lifecycle/cancellation reports and explicit publish/discard API |
| Native external expert allocation/view/registry, direct-pointer observation, `MUL_MAT_ID` consumption, binding group atomicity/rollback, native release completion | **llama.cpp/ggml wrapped by forgeCORE** | Existing R12.3/FC-N15 path unchanged; async completion -> native registration is an explicit consumer transition; publication is an explicit quiescent-boundary bind |

RAMforge remains independent of raw FFI and owns all policy/budgets/group
semantics. forgeCORE remains policy-neutral and independent of RAMforge/Studio.

### 1.2 Completion, registration and publication separation

RAMforge now makes three distinct stages explicit:

1. **Provider completion:** `poll_async_expert_transfers` queries each provider
   job once. `Pending` keeps the job and all staging/device budget charged.
   `Completed` requires full provider invariants (contract version 1, exact byte
   length, full completed bytes, zero failed/unknown/inflight bytes, both
   provider retentions released, terminal timestamp present).
2. **Native registration:** on proven provider completion, RAMforge releases
   the pinned staging owner, creates a read-only device view, registers the
   destination in the existing native external-expert registry, verifies the
   native `ExternalDevice` observation (`copied_bytes == 0`, direct-pointer
   binding) and records the resource as `Registered` with async provenance
   (`async_policy_job_id`, optional `async_group_id`). Registration is **not**
   visibility to inference. Ungrouped FC-ASYNC-02 jobs retain their explicit
   generic `bind_expert_group` compatibility; resources owned by an async
   publication group remain unpublished and generic binding rejects them.
3. **Explicit publication/binding:** `publish_async_expert_group` is the only
   way to make a group's resources inference-visible. It requires the group to
   be `ReadyForPublication` (every expected expert member provider-completed
   and registered unpublished, no pending/failed members, manager not
   fail-closed), validates exact member/resource identity and invokes the
   existing atomic native group bind at a quiescent boundary. Only after native
   bind succeeds does it mark resources published/bound and move the group to
   bounded terminal history. Repeated publication with the same binding
   generation is idempotent (`already_published = true`); a stale expected
   generation is rejected.

A completed transfer therefore never automatically implies publication.
Publication is explicit, all-or-nothing for the group's expected expert set,
and cannot occur for an incomplete, failed, discarded or failed-closed group.

### 1.3 Bounded publication groups and partial progress

- `CudaAsyncExpertTransferGroupSpec` creates one group for a fixed tensor/layer/
  F32 shape and non-empty unique expected expert set. Active groups are bounded
  (`DEFAULT_MAX_ASYNC_EXPERT_GROUPS = 16`, configurable 1..=1024); terminal group
  metadata history is bounded (`MAX_ASYNC_EXPERT_GROUP_HISTORY = 64` with
  eviction counters). Existing pending-job/staging/device-budget limits remain.
- Group members have distinct states: `NotSubmitted`, `Pending`,
  `RegisteredUnpublished`, `Published`, `FailedRetained`, `Discarded`. Group
  states: `Pending`, `ReadyForPublication`, `Published`, `FailedRetained`,
  `Discarded`. Reports expose per-member job/resource identity, failure text,
  submitted/pending/registered-unpublished/published/failed/discarded counts
  and publication binding generation.
- Clean pre-submit admission failures (validation, pending limit, staging limit,
  device budget) leave the group/member unchanged and retryable once capacity
  becomes available. Submitting a non-expected or duplicate expert is rejected.
- Partial progress is safe: completed/registered members of an incomplete group
  are unpublished, cannot be bound generically, and block `cleanup()` until the
  group is explicitly published or discarded. A group becomes ready only when
  every expected member is `RegisteredUnpublished`.
- If any member fails provider execution or consumer registration, the group
  becomes `FailedRetained` and cannot be published. Safe unpublished members
  can be explicitly discarded (`discard_async_expert_group` releases only those
  members); the failed-retained member's owner/budget charge remains retained
  and `cleanup()` remains incomplete. A failed-retained group is never moved to
  clean history; it stays visible for restart diagnostics.
- `discard_async_expert_group` is refused while any member still has pending
  provider work (`Busy`); for a complete/partial group with no failed member it
  releases all unpublished members and moves the group to `Discarded` history.
  Repeated discard is idempotent; publishing a discarded group is refused.

### 1.4 Capacity and resource invariants

| Invariant | Enforcement |
|---|---|
| Pending jobs <= `max_pending_jobs`; host staging outstanding <= `max_staging_bytes` | Checked before policy id/budget/device/provider work; rejection counters; surviving jobs unchanged; retry allowed after capacity frees |
| Device budget charged exactly for each admitted job/resource, released only after native resource release + owner release | `DeviceMemoryBudget` reserve/commit/pending-release/finalize; verify_accounting passed in all clean/failure tests; failed-retained job reservation intentionally remains charged |
| Active groups <= max active groups; history bounded with eviction accounting | Group creation rejection before side effects; published/discarded groups moved to bounded history; failed groups remain active/fail-closed |
| One exact provider identity per job and one exact native resource identity per registration | Monotonic policy/provider ids; provider snapshot invariants validated before acceptance/completion; member mapping stores exact job/resource/generation |
| No incomplete/failed/unpublished group member visible to inference | Generic `bind_expert_group` rejects unpublished group resources; `publish_async_expert_group` requires complete ready group + atomic native bind; cleanup barrier refuses active unpublished groups |
| No new admission/registration/publication/overwrite after async failure | Manager `async_failed_closed` blocks async/sync registration, async submission, group creation/member submission, generic binding/publication and in-place overwrite; unbind/release/discard/cleanup remain available only to reduce exposure safely |
| Release/drain cannot lose metadata while budget remains charged | Immediate and deferred finalization keep the resource in `PendingRelease` until owner release and budget finalization both succeed; failures remain retryable by `drain_pending_releases` |

## 2. Failure and cancellation model

### 2.1 Failure path review and dispositions

| Failure point | Provider behavior | RAMforge consumer behavior | Validation |
|---|---|---|---|
| Before submission (validation/capacity/budget) | No identity/retention/GPU/stats side effect | No job/group-member mutation; bounded rejection counters; retryable | Provider CPU validation test; RAMforge unit spec validation + RTX pending/staging/budget/group-cap rejections |
| Native submission uncertain or completion-fence record fails immediately after submission | Process latch; ownership leaked/retained; `FailedRetained` history/stats with reserved identity and failed bytes; unresolved guard stays set; shutdown `Busy` | Fatal submit error latches consumer `async_failed_closed`, leaks staging/device owners and keeps budget charged; grouped member/group marked `FailedRetained` | Provider test-only fence-failure injection child on RTX 3050; source-traced uncertain submit path |
| Pending execution failure/quarantine (`FailedRetained`) | Stable terminal error; retentions retained, failed bytes full, shutdown refused, restart required | Poll latches consumer fail-closed, forgets provider job/staging/device owners, records bounded `FailedRetained` history, marks group member/group failed, no publication | Provider CPU partial-failure child + RTX forced-quarantine child; RAMforge failure child via registration conflict |
| Lost/delayed completion observation or timeout | Timeout returns `NotReady`, job remains pending/retained; cached terminal snapshot idempotent | `wait_async_expert_transfers` timeout returns `timed_out` with job still pending/charged; later poll/wait completes exactly once; huge timeout returns typed InvalidConfiguration; no duplicate accounting on repeated poll/snapshot | Provider timeout/large-timeout test; RAMforge wait/poll lifecycle + repeated snapshots |
| Duplicate/stale observations/identity | `query`/`wait`/`cancel` terminal idempotent; stale generation/foreign epoch history lookup rejected | Consumer identity is owned handles; repeated `poll` after completion does not re-register/release; repeated group publish idempotent; stale group binding generation rejected | Provider terminal/stale tests; RAMforge repeated publish/poll/snapshot and stale generation test |
| Native registration fails after provider completion | Provider job already `Completed` and retentions released | Staging released; consumer fail-closed retains unregistered device owner + budget charge, records `FailedRetained` member/group; generic bind/publication refused; safe sibling discard releases only its own resource | **Real RTX 3050 child injection:** conflicting native resource id 2 occupied after provider submission; job 1 completes/registers unpublished, job 2 registration fails; budget 1024 -> 512 after safe discard; cleanup incomplete |
| Binding/publication failed or stale | Provider not involved; provider completion never publishes | Generic bind rejects unpublished group resources / failed-closed manager; native group bind rollback/quarantine guarantees from FC-N15 apply; failed publish leaves group ready/unpublished or fail-closed; no partial visibility | RAMforge RTX partial group binding refusal, stale generation, cleanup barrier, group publish/discard tests |
| Shutdown / cleanup with unresolved work | Runtime shutdown refuses `Busy` while unresolved guard/process latch exists; clean success only after drain | `cleanup()` reports incomplete for pending jobs, failed-closed state or active unpublished groups; skips active group resources; clean cleanup unbinds/releases published resources and returns budget/native state to zero | Provider shutdown tests; RAMforge cleanup barrier/published/discard/failure tests |
| Release/drain failure (owner release or budget finalize) | Provider release completion reports exact destruction/error; no double release | Resource remains `PendingRelease` in map/budget ledger until both owner and budget finalize succeed; drain retries; metadata not dropped early | Source-reviewed disposition; clean immediate/deferred release paths tested; native owner-release failure injection remains untested |

### 2.2 Cancellation semantics by stage

`async_expert_transfer_lifecycle(policy_job_id)` returns an explicit lifecycle
stage and cancellation disposition; no cancellation success is fabricated:

| Stage | Stage / disposition | Meaning |
|---|---|---|
| Before submission | Group member `NotSubmitted`; validation/admission rejection leaves no job | No provider job or side effect exists to cancel; adjust capacity/budget or retry |
| Pending provider work | `PendingProvider` / `UnsupportedPendingProviderWork` | `request_async_expert_transfer_cancellation` returns `in_flight_cancellation_supported = false`, `state_unchanged = true`; job stays pending/retained/charged |
| Completed provider work, registered unpublished | `RegisteredUnpublished` / `DiscardUnpublishedOnly` | Provider completion is not cancellation; discard the unpublished group (`discard_async_expert_group`) or release ungrouped resource after observation; never auto-publish |
| Published / bound resource | `PublishedBound` / `UnbindThenRelease` | Inference-visible; explicit unbind then release at a quiescent boundary; no cancellation state exists |
| Failed-retained / quarantine | `FailedRetained` / `RestartRequired` | No in-process reclaim/cancellation; restart required (provider latch or consumer fail-closed retention) |
| Released / discarded | `ReleasedOrDiscarded` / `NoActionAlreadyReleased` | Resource no longer present; immutable job history remains terminal metadata |

True in-flight cancellation remains unsupported by provider contract version 1;
safe support would require a versioned provider extension proving no source read
or destination write remains (or explicit quarantine), plus hardware validation
and migration. No optimistic cancellation API was added.

## 3. Implementation summary

### 3.1 forgeCORE provider (`8d7a2c5...`)

- `crates/forge-core/src/gpu/expert_transfer.rs`: pre-submit identity allocation;
  submitted accounting only after native transfer + fence success; coherent
  `FailedRetained` stats/history on post-submit fence or uncertain native
  submission failure with fail-closed ownership leak/latch; `wait_timeout`
  overflow returns typed error; multi-job/partial-failure unit tests and
  test-only fence-failure injection test.
- `crates/forge-core/src/gpu.rs`: cfg(test)-only one-shot fence failure flag.
- `crates/forge-core/tests/cuda_expert_transfer_real.rs`: RTX 3050 concurrent
  two-job retention/identity/completion/accounting/fence/D2H test.
- Provider evidence:
  `docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md`.

### 3.2 RAMforge consumer

- Additive public types/constants in `crates/ramforge-runtime/src/cuda_external_experts.rs`
  and re-exports in `lib.rs`: group spec/state/member state/report/stats/groups
  snapshot/publish report; lifecycle stage/disposition/report;
  `DEFAULT_MAX_ASYNC_EXPERT_GROUPS`, `MAX_ASYNC_EXPERT_GROUP_HISTORY`.
- Additive manager methods: `begin_async_expert_transfer_group`,
  `begin_async_register_expert_slice_in_group`,
  `publish_async_expert_group`, `discard_async_expert_group`,
  `configure_async_expert_transfer_group_limit`,
  `async_expert_transfer_group_stats`, `async_expert_transfer_group_report`,
  `async_expert_transfer_groups_snapshot`, `async_expert_transfer_lifecycle`.
  Existing FC-ASYNC-02 APIs remain compatible.
- Hardened failure/cleanup behavior: failed-closed refusal for sync
  registration/generic binding/overwrite/group operations; unpublished-group
  binding gate; group-aware poll transitions; cleanup barrier/skip; release/
  drain metadata retention until owner+budget finalization; checked timeout
  arithmetic.
- Tests added: CPU unit validation/report-state tests; RTX 3050 group lifecycle
  success/publication/parity/discard test (6/6 total in file including prior
  sync/async regressions) and RTX 3050 child post-submit registration-failure
  injection test.
- Provider pin upgraded to `666ffa94...` in `Cargo.toml`, `Cargo.lock`,
  `EXPECTED_FORGECORE_REV`, `R12_4_FORGECORE_REV`, and verifier comment; native
  manifest/pin/digest unchanged and verifier re-run.

## 4. Validation executed

Environment: Linux x86_64; NVIDIA GeForce RTX 3050 Laptop GPU, compute capability
8.6, driver 620.85.02, 3790 MiB visible; Rust 1.100.1; cached CUDA 13.5.37;
F32 fixture `forgeCORE/crates/forge-core/tests/fixtures/gguf/tiny-qwen2moe.gguf`.
RAMforge validation ran in clean clone `/var/tmp/ramforge-fc-async-03b` of
current `main` `2046c6f` (including N3 bounded CPU inference work) + FC-ASYNC-03
changes, preserving all N3 changes and evidence. The earlier isolated
`554df8d` run was superseded by this merged-baseline validation.

| Check | Result | Log |
|---|---|---|
| RAMforge consumer unit CPU (`cuda_external_experts::tests`) | **2 passed / 0 failed** | `logs/unit_cpu.log` |
| RAMforge CPU workspace tests | **1,336 passed / 0 failed / 144 ignored** (merged N3 baseline 1,334 + 2 new group unit tests; 142 prior ignored + 2 new ignored RTX tests) | `logs/workspace_cpu.log` |
| RAMforge CUDA-linked workspace tests (separate fresh target) | **1,336 passed / 0 failed / 144 ignored** (merged N3 baseline + FC-ASYNC-03 changes; CUDA-enabled native libraries) | `logs/workspace_cuda_build.log` |
| RTX 3050 `cuda_external_experts_real` (6 ignored hardware tests) | **6 passed / 0 failed**: group lifecycle/publication/parity/discard; post-submit registration-failure child injection; FC-ASYNC-02 async lifecycle; FC-ASYNC-02 admission/budget rejection; existing sync budget/validation rollback; existing 24-resource quiescent-boundary consumption/parity | `logs/hw_cuda_external_experts_real.log` |
| Clippy workspace | exit 0; pre-existing warning classes only; no warning in new FC-ASYNC-03 code | `logs/clippy.log` |
| Scoped rustfmt / diff check | changed Rust files and `lib.rs` export hunk rustfmt-clean; `git diff --check` exit 0 | `logs/fmt_check.log`, `logs/diff_check.log` |
| `cargo fetch --locked` / `cargo check --workspace --all-targets --locked` | both exit 0 (pre-existing warnings only) | `logs/cargo_fetch.log`, `logs/workspace_check.log` |
| Native verifier (manifest/pin/hash/digest/symbols) | **exit 0** (unchanged candidate native tree, 7/7 required symbols, 172 sm_86 ELF entries) | `logs/verify_native.log` |
| Changed-doc relative links / placeholders | **108 relative links in 6 changed docs, 0 missing**; no placeholder tokens | `logs/check_docs.log` |
| Provider validation (forgeCORE) | CPU workspace **576/0/86**; strict CPU/CUDA Clippy, fmt, rustdoc; RTX targeted **16/0** (`cuda_expert_transfer_real` 3 incl. new multi-job, CUDA unit ignored 3 incl. fence-failure injection, `gpu_foundation_cuda` 7, `cuda_async_real` 3); docs 682/146 0 missing; fixtures OK | forgeCORE `docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/logs/` |

### 4.1 RTX 3050 real implementation evidence

- **Group success (`cuda_async_expert_transfer_group_lifecycle_publication_parity_and_discard`):**
  four provider jobs coexist for one `tiny-qwen2moe` F32 tensor (512 B per
  expert, 4 experts); pending limit 2 rejected the third submission with group
  left retryable; first two jobs completed/registered unpublished; generic
  binding and cleanup barrier refused while unpublished/incomplete; remaining
  two submitted/completed -> `ReadyForPublication`; explicit publish bound all
  four with `copied_bytes = 0`, binding generation 1; repeat publish idempotent;
  stale generation rejected; decode parity vs normal GPU baseline
  **`max |Δlogit| = 0.0`**, argmax 18; second group explicitly discarded and its
  resource released; final cleanup complete with budget/reservations/native live
  resources zero; provider accounting deltas exactly 5 submitted/completed
  operations and 5 × 512 bytes.
- **Post-submit consumer registration failure injection
  (`cuda_async_expert_group_post_submit_registration_failure_retains_and_blocks_publication_in_child`):**
  two jobs submitted in a group; then an independent native external-device
  resource with conflicting resource id 2 was registered (real native conflict,
  not a mock). Job 1 completed/registered unpublished (resource 1); job 2's
  provider completed but RAMforge registration failed on duplicate id 2. Manager
  latched fail-closed (`completed_jobs = 1`, `failed_jobs = 1`,
  `retained_failed_jobs = 1`, `completed_resource_registrations = 1`, staging 0,
  budget 1024 B). Group became `FailedRetained` (member 0
  `RegisteredUnpublished`, member 1 `FailedRetained`); publish/generic bind/
  sync registration/async registration/group creation all refused; safe discard
  released member 0 (budget 512 B remaining, accounting verified) while member
  1's failed reservation remained charged; lifecycle reports showed
  `RegisteredUnpublished` -> `ReleasedOrDiscarded` for job 1 and
  `FailedRetained`/`RestartRequired` for job 2; cleanup incomplete with
  failed-closed/group errors; child process exits for OS cleanup.

## 5. Behavior classification

| Capability | Classification |
|---|---|
| Provider version-1 multi-job identity/retention/stream/fence/completion/accounting; post-submit failure accounting; cancellation-unsupported semantics | **Implemented + automated CPU tested + RTX 3050 hardware-validated at provider scope** |
| Provider hardware device-loss/reset or arbitrary native-call fault injection; live cancellation | **Unsupported / untested** (existing bounded forced-quarantine/test-only fence seam only) |
| RAMforge bounded async jobs + group admission/progress/publication/discard/lifecycle reports; package/device budgets; cleanup barrier; fail-closed consumer behavior | **Implemented + automated CPU tested + RTX 3050 hardware-validated** |
| Real RAMforge post-submit registration failure after provider completion | **Injected + hardware-validated** (native resource-id conflict child test) |
| Native release owner-release/budget-finalize failure retry path | **Implemented/source-reviewed; native failure injection untested** |
| Native atomic bind rollback/quarantine relied on by group publish | **Existing FC-N15 provider guarantee**; inherited, not re-injected in this campaign |
| Overlap, scheduler, speculative prefetch, performance, automatic publication, in-flight cancellation, device-loss recovery, quantized/F16/BF16 async experts, multi-GPU, real-model inference, manual acceptance | **Unsupported / untested / out of scope; NO-GO** |

## 6. Limits, next dependency and handoff

- This is a bounded owner-thread *publication/lifecycle* foundation: multiple
  transfers can coexist and progress independently, but the caller still drives
  submission/polling/wait and explicit publication; there is no background
  transfer queue, priority scheduler, prefetch policy, overlap or performance
  claim.
- A failed-retained consumer or provider member intentionally retains ownership/
  budget until process restart; safe sibling resources can be discarded, but
  cleanup cannot return to zero residue when a failed member exists.
- Release-owner/budget-finalize failure retry semantics are hardened by
  construction but not hardware-injected. Provider device-loss/reset and live
  in-flight cancellation remain unsupported and require separate contract
  decisions.
- **Next justified technical dependency:** a separately authorized, still
  non-overlapping bounded transfer-queue/scheduling policy in RAMforge
  (deterministic ordering/backpressure and progress/publication callbacks over
  this group lifecycle foundation) — or, independently, a versioned provider
  cancellation/device-loss contract with hardware validation. Overlap,
  speculative prefetch and performance tuning are **not** authorized by this
  result and remain NO-GO.

## 7. Publication, synchronization and log index

- **forgeCORE provider publication:** branch
  `campaign/fc-async-03-expert-transfer-pipeline` pushed and public `main`
  fast-forwarded from `692d6003f1ef6461106a968399090fa7bff758fb` to
  `666ffa94cb2043abd0a2c8a6b218227559b83c01` (implementation
  `8d7a2c524f08aae9c66061e741daf4ed1f2e5562`; fast-forward only, no
  force-push/history rewrite). Remote refs confirmed branch and `main` at
  `666ffa94...`; provider evidence:
  `docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md`
  in forgeCORE. Native upstream pin `b13531` `517de4be...` and manifest
  `c6a3ac77...` 14/30 unchanged; no native tree rebuild or digest change.
- **RAMforge publication state:** code commit `c63311d0b6c47cfd0778843ea10c96b27bb04d53` on top of current `main`
  `2046c6f258ccf3ac04c08479ef4cefd1970ce3c9` (N3 bounded CPU inference work
  preserved intact); this report/log/index commit follows immediately on `main`
  and is then pushed fast-forward to `origin/main` without force-push or history
  rewrite. The exact final RAMforge HEAD and forgeCORE/RAMforge issue/Project #6
  links are recorded in Hub after publication.
- **Coordination:** forgeCORE issue created for FC-ASYNC-03 provider work;
  RAMforge issue created for FC-ASYNC-03 consumer/publication-group/failure
  assurance; Project #6 README and items updated with exact commits, unchanged
  native provenance, validation evidence, limitations and next handoff. No
  Studio modification; N3 commit/report contents were not modified.
- **Manual validation:** **NOT TESTED**. No overlap/scheduler/prefetch/
  performance, automatic publication, in-flight cancellation, device-loss
  recovery, quantized/F16/BF16 async expert, real-model/NemoChonk or
  production-readiness claim.

Logs are under `logs/`.
