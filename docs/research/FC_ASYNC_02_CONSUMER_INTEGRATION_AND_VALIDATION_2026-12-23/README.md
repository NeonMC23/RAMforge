# FC-ASYNC-02 — RAMforge async expert-transfer consumer integration and validation

**Campaign:** FC-ASYNC-02 (forgeCORE provider assurance/publication workstream plus
RAMforge consumer integration, native adoption, real RTX 3050 path validation and
Hub synchronization).
**Date:** 2026-12-23.
**Provider candidate:** forgeCORE branch `campaign/fc-async-01-expert-transfer`
at **`692d6003f1ef6461106a968399090fa7bff758fb`** (provider implementation
`6b030494efe47facbb3a296d0cae5112142ba785`; FC-ASYNC-02 provider evidence
commit `692d600...`); public branch push verified by `git ls-remote`.
**Provider contract:** `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`, additive H2D
owned-pinned-host → owned-device-local job contract (one runtime/device/owner
thread).
**Native substrate:** upstream llama.cpp/ggml `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` plus forgeCORE manifest
`c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`
(14 ordered patches / 30 changed files; FC-N15 patch 0010 and FC-N14 patch
0007 included).
**RAMforge implementation / evidence commits:** code commit `576991f16bd044b448ad41fb18c0982ab71cb7fc`;
docs/evidence commit containing this report follows immediately on `main`
(final HEAD recorded in the RAMforge issue and Project #6).
**Manual validation:** **NOT TESTED** (not performed on the user's behalf).
**Pipeline overlap / scheduler / prefetch / performance / production readiness:**
**NO-GO** (unchanged; this campaign validates one bounded provider-consumer
primitive path, not a pipeline).

## 1. Scope and ownership boundary

| Fact / decision | Owner | Implemented / validated in this campaign |
|---|---|---|
| Provider job identity (`runtime_epoch`, monotonic non-wrapping `job_id`, `job_generation`), explicit native handle retention, provider-owned transfer stream and completion fence, completion-time transfer accounting, bounded terminal history, unresolved-job shutdown gate, `FailedRetained` fail-closed state | **forgeCORE** | Implemented/assured in provider commit `6b03049`; CPU/CUDA/RTX provider validation recorded in forgeCORE `docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md`; published at candidate commit `692d600...` |
| Bounded pending-job admission, host staging budget, device-memory budget reservation/commit/release, policy job ids and resource mapping, pinned staging owner lifetime, completion polling/registration orchestration, explicit quiescent-boundary binding, fail-closed consumer retention, bounded consumer metadata history and completion accounting presentation | **RAMforge** | Implemented in `crates/ramforge-runtime/src/cuda_external_experts.rs` as a narrow adapter over `GpuExpertTransferJob`; deterministic/adapter and RTX 3050 validation in this report |
| Native CUDA allocation/upload/query/fence proof, external device buffer registration, native `MUL_MAT_ID` consumption | **llama.cpp/ggml wrapped by forgeCORE** | Unchanged native pin; candidate manifest rebuilt/verified; existing R12.3 native observation path used after async completion |
| Scheduler, prefetch/backpressure/cache policy, compute/transfer overlap, publication automation, device-loss recovery, in-flight cancellation, Studio | **RAMforge policy (future) / unsupported** | **Not implemented / excluded**; no claim |

RAMforge does not link `forge-sys`, does not call llama.cpp/ggml FFI directly,
and owns no provider-internal state. forgeCORE remains independent of RAMforge
and Studio. No Studio file was modified.

## 2. Preservation of prior FC-N14 / FC-N15 local findings

The provider candidate branch includes two earlier locally validated forgeCORE
campaigns whose evidence remains in the repository (not rewritten or
reclassified):

- **FC-N14 (commit `87c1a6f`, evidence `2ce951d`)** — ExpertStreaming
  registration ordering/cleanup hardening from the FC-N23-07 OOS-1 follow-up:
  Rust validation/preflight before native registration, infallible commit after
  native success, explicit defensive `ExpertStore` rollback cleanup preserving
  pre-existing specs, templated native stream FFI guard preventing allocation
  before `try`, generation/retry preservation and deterministic wrong-generation
  release failures. Evidence: forgeCORE
  `docs/evidence/FC_N14_EXPERT_STREAMING_REGISTRATION_2026-12-23/README.md`.
  Validated in that campaign by source trace, deterministic FFI allocation
  harnesses, CPU unit/workspace tests, compiled CUDA target and RTX 3050
  registration/lifecycle tests (`cuda_expert_streaming_real` 6/6,
  `cuda_expert_demand_streaming_real` 5/5). Its manifest `f496f358...` was
  superseded by FC-N15's `c6a3ac77...`.
- **FC-N15 (commit `298539d`, evidence `b49fbaa`)** — ExpertStreaming lifecycle
  integrity and async readiness: release preflight/infallible commit and
  fail-closed conflicts, all-or-nothing bind/unbind compensation with
  quarantine/restart latch, single model-level owner lease preventing
  cross-context corruption, CPU/GPU streaming API isolation, CUDA expert pointer
  table allocation exception safety in native patch 0010, completion-time async
  `MUL_MAT_ID` consumption, bound-release binding-generation advancement,
  quarantined-registry admission refusal, demand cleanup error aggregation,
  teardown quarantine recheck and diagnostics. Evidence: forgeCORE
  `docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md`. Validated in
  that campaign by deterministic allocation-failure harnesses, CPU/MSRV and
  CUDA-build workspace tests, strict fmt/Clippy/rustdoc and RTX 3050 targeted
  suites (**19 passed / 0 failed** across streaming/demand/async/deferred/dense
  tests).
- **Current status distinction:** FC-N14/FC-N15 were implemented and locally
  validated at their recorded scope; their commits are ancestors of the
  published provider candidate `692d600...`. Their evidence documents retain
  their campaign-time "local/unpublished" state; publication of the candidate
  branch (and final `main` state recorded in §8/Hub) does not expand their
  validation claims. They do not implement the RAMforge async consumer, a
  scheduler, overlap, device-loss recovery or manual acceptance.

## 3. RAMforge consumer adapter

### 3.1 Public surface (additive; schema version 1)

All types are exported from `ramforge-runtime`:

- `CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION = 1`,
  `DEFAULT_MAX_ASYNC_EXPERT_TRANSFERS = 16`,
  `DEFAULT_MAX_ASYNC_EXPERT_STAGING_BYTES = 64 MiB`,
  `MAX_ASYNC_EXPERT_TRANSFER_HISTORY = 64`.
- `CudaAsyncExpertTransferState { Pending, Completed, FailedRetained }`.
- `CudaAsyncExpertTransferReport` — policy job id/resource identity/tensor
  metadata plus exact provider identity (`provider_runtime_epoch`,
  `provider_job_id`, `provider_job_generation`, `provider_contract_version`),
  provider stream/completion-event ids, Unix-epoch `submitted_ns`/`terminal_ns`,
  provider byte accounting (`submitted`/`completed`/`failed`/`unknown`/`inflight`),
  explicit retention/release flags, staging release, device-budget commit and
  bounded failure text.
- `CudaAsyncExpertTransferSubmission`, `CudaAsyncExpertTransferStats`,
  `CudaAsyncExpertTransferDrainReport`, `CudaAsyncExpertCancellationReport`,
  `CudaAsyncProviderAccountingSnapshot`, `CudaAsyncExpertTransferSnapshot`.
- `CudaExternalExpertManager` methods:
  `configure_async_expert_transfer_limits`,
  `begin_async_register_expert_slice`, `poll_async_expert_transfers`,
  `wait_async_expert_transfers`,
  `request_async_expert_transfer_cancellation`,
  `async_expert_transfer_stats`, `async_transfer_snapshot`.
- Existing synchronous registration/binding/release/cleanup API remains
  compatible; `CudaExternalExpertError` adds one `Busy(String)` admission
  variant. `cleanup()` now refuses incomplete completion if async jobs are
  pending/fail-closed while still releasing other unbound registered resources.

### 3.2 Admission and ownership sequence

`begin_async_register_expert_slice` executes in this order on the caller/owner
thread (all handles remain `!Send + !Sync`):

1. Existing slice validation (manager open, F32 only, `blk.<layer>.*_exps.weight`
   routing-name/layer/expert/shape/byte checks, duplicate registered or pending
   resource checks, metadata consistency for all slices of one tensor).
2. Consumer failed-closed refusal.
3. RAMforge pending-job limit check (`Busy`, increments admission rejection).
4. RAMforge host-staging byte limit check (`Busy`, increments staging/admission
   rejection).
5. Policy job/resource id allocation with overflow checks; RAMforge
   `DeviceMemoryBudget::reserve` charge; runtime device allocation; budget
   commit; runtime owned `HostPinned` allocation and synchronous copy of caller
   bytes into staging.
6. forgeCORE `GpuRuntime::submit_expert_transfer(&source, 0, &owner, 0, bytes)`;
   snapshot invariants are checked (contract version, byte counters, both
   provider endpoints retained, retentions not released). The returned report
   is always `Pending`.
7. RAMforge records stats/bounded pending state; caller's input slice may be
   dropped immediately because the provider owns retained native handles and
   RAMforge owns the staging/device owners until completion observation.

Pre-submit validation failures occur before budget/device/provider mutation.
Clean pre-submit allocation/copy/provider-validation errors release staging and
device owners and finalize/cancel the budget charge. A fatal/uncertain provider
submit error, or a failed post-submit snapshot invariant, latches consumer
`async_failed_closed`, retains/leaks staging + device owners and keeps the
committed budget charge (never frees bytes against unresolved provider state).

### 3.3 Completion, failure, cancellation, cleanup and accounting

- **Poll/wait:** `poll_async_expert_transfers` queries each provider job once
  without blocking. `Pending` stays pending. `Completed` requires provider
  snapshot invariants (contract 1, full `completed_bytes == byte_size`,
  `failed_bytes == unknown_bytes == inflight_bytes == 0`, both provider
  retentions released, terminal timestamp present). RAMforge then releases the
  pinned staging owner, creates a read-only device view, registers the buffer in
  the existing native external-expert streaming registry, verifies the native
  `ExternalDevice` observation (`copied_bytes == 0`, direct-pointer binding
  verified) and inserts the ordinary registered resource. Upload completion is
  **not** automatic binding/publication; callers bind explicitly at a quiescent
  boundary via existing `bind_expert_group`. Wait loops poll until timeout
  (returns `timed_out = true` with the job still pending/retained).
- **Provider failure / uncertain observation:** `FailedRetained` or a provider
  query error latches consumer fail-closed state, forgets/retains provider job
  + staging + device owners, keeps the budget charged, records a bounded
  `FailedRetained` history entry/failure text and refuses further async
  admission. A consumer completion/registration error after provider completion
  similarly latches fail-closed retention of the unregistered device owner and
  records failure; provider accounting in the report remains truthful.
- **Cancellation:** a pending `request_async_expert_transfer_cancellation`
  calls provider `cancel()`, observes `CancellationUnsupported`, increments
  request/unsupported counters and returns `in_flight_cancellation_supported =
  false`, `state_unchanged = true` with pending state/staging/budget unchanged.
  Terminal history ids return their recorded state; unknown ids return
  `NotFound`. No cancellation state is fabricated.
- **Cleanup:** `cleanup()` reports pending async jobs and any fail-closed reason
  as errors and cannot be `complete` while unresolved; ordinary registered
  resources from completed async uploads are cleaned through the existing
  unbind/release/deferred-release path, returning device budget and native state
  to zero when all jobs have completed and been cleaned.
- **Accounting:** RAMforge stats track submitted/completed/failed jobs,
  submitted/completed/failed/unknown bytes, pending count, retained failed jobs,
  staging outstanding/peak/limit, pending/staging/budget admission rejections,
  cancellation requests/unsupported, completed registrations and bounded
  history/evictions. `CudaAsyncExpertTransferSnapshot` carries a serializable
  mirror of forgeCORE completion-time `GpuTransferAccounting` alongside the
  exact `DeviceBudgetSnapshot` and `verify_accounting()` remains the budget
  authority. Limits are sampled snapshots, not overwrite-corrected after
  reconfiguration.

### 3.4 Explicit non-claims and limits

- No pipeline, scheduler, prefetch, automatic publication/binding, overlap or
  performance claim. Transfers are still driven/quiesced by the owner thread;
  there is no background compute/transfer concurrency.
- F32 routed-expert fixture scope only; no quantized/F16/BF16 async upload claim.
- No in-flight cancellation, no device-loss/reset recovery, no CUDA-driver
  failure injection at every call, no multi-GPU/peer transfer, no borrowed host
  or D2H/D2D/H2H provider jobs.
- Consumer failure/corruption branches after provider submission are
  source-reviewed and fail-closed by construction; they are **not** all
  hardware-injected in RAMforge tests. Provider failure/quarantine was validated
  in forgeCORE synthetic/RTX test seams; hardware device-loss remains untested.
- Manual validation remains **NOT TESTED**.

## 4. Dependency pin and native adoption

| Item | Previous production baseline | FC-ASYNC-02 consumer candidate |
|---|---|---|
| RAMforge branch / starting HEAD | `main` `05d88bc6ba6dde774b9ac80df69d075bad3f2b9e` | `main`; code commit `576991f16bd044b448ad41fb18c0982ab71cb7fc` + docs/evidence commit containing this report |
| forgeCORE dependency | `8fe14e3df04bad9f980c8dba09a14942056d211e` | **`692d6003f1ef6461106a968399090fa7bff758fb`** (exact immutable rev in `Cargo.toml`, `Cargo.lock`, `EXPECTED_FORGECORE_REV`, `R12_4_FORGECORE_REV`; no path/patch override) |
| Native upstream | `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` | unchanged `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` |
| Native series/manifest | 14/30 manifest `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c` | **14/30 manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`** (FC-N14 patch 0007 templated stream guard; FC-N15 patch 0010 CUDA expert pointer-table exception safety; downstream blob-index/hash-only patch shifts) |
| Applied critical hashes | `ggml-cuda.cu` `88fe8656...`, `llama-context.cpp` `5ee7f9c7...`, `llama-kv-cache.cpp` `19d87fce...` | `ggml-cuda.cu` `364cb4f63945a7dbbd745fed4b6ba46510f7d1565ff893f60f3ab38c82778e82`; `llama-context.cpp` `210707682e389e55701f4dc933f143e606a4b898b3807e0662c51dc03c020a79`; `llama-kv-cache.cpp` `c5b31f0cd049fa8839323c87c3868f0761f8867d8a3dcdcee0de8d841ba11426`; `ggml-cuda.h`/`llama.h` unchanged |
| Patch 0014 SHA-256 | `7e4f4480...` | `66396433e5455f858524860b9ee643887a236533a7a7ca00475bb5bbc9bf7e5d` |
| Native candidate tree | sibling `../native` (old manifest `65a4b14b...`) | fresh clean tree `/var/tmp/forge-async02-native` built from exact pin + candidate manifest (CPU `build`, CUDA `build-cuda`), then installed at canonical sibling `/home/neon/Documents/CODE LOCAL/forge/native`; old N2.3 tree preserved at `/var/tmp/ramforge-native-n23-backup-2026-12-23`; verifier passed on both trees; old/new artifacts never mixed |
| Reference CUDA artifact SHA-256 | `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a` | **`a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`** (`libggml-cuda.so.1.3.0`, measured from the fresh canonical-flag rebuild) |

`runtime_intel/residency.rs` native upstream pin remains
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (unchanged).
`scripts/verify-native-r124.sh` updated for candidate manifest/rev/patch-0014
and applied hashes plus actual CUDA digest and required R12.2–R12.4 symbols.
The fresh candidate tree was installed at the canonical sibling
`/home/neon/Documents/CODE LOCAL/forge/native`; the previous N2.3 tree is
preserved at `/var/tmp/ramforge-native-n23-backup-2026-12-23` and the two were
never mixed. Tests executed against `/var/tmp/forge-async02-native`; the
installed copy has identical source, source hashes and artifact digest and
passes `scripts/verify-native-r124.sh`.

## 5. Validation executed

Environment: Linux x86_64; NVIDIA GeForce RTX 3050 Laptop GPU, compute capability
8.6, NVIDIA driver 620.85.02, 3790 MiB visible; Rust 1.100.1; cached CUDA
13.5.37 nvcc; cmake from cached toolchain; F32 fixture
`forgeCORE/crates/forge-core/tests/fixtures/gguf/tiny-qwen2moe.gguf`.
Validation used the clean clone `/var/tmp/ramforge-fc-async-02` of RAMforge
`main` `05d88bc` with only FC-ASYNC-02 changes, isolated from unrelated
pre-existing worktree edits in the canonical checkout.

| Evidence class | Result | Log |
|---|---|---|
| Native provenance | 14-patch clean replay from `b13531` reproduces 30 files; manifest hash-check/verify-applied/verify-series/pin checks pass; fresh CPU and CUDA 13.5.37 (`86-real`) builds exit 0 (`NATIVE_BUILD_DONE`) | `logs/provider_hash_check.log`, `logs/provider_verify_applied.log`, `logs/provider_verify_series.log`, `logs/provider_verify_pin.log`, `logs/native_apply.log`, `logs/native_cpu_build.log`, `logs/native_cuda_build.log`, `logs/native_build_tree_hashes.log`, `logs/native_all_digests.log` |
| RAMforge dependency freshness | `cargo fetch --locked` exit 0; `Cargo.lock` resolves `forge-core`/`forge-staging`/`forge-sys` to `692d600...`; `cargo check --workspace --all-targets --offline --locked` exit 0 (pre-existing warnings only) | `logs/cargo_fetch.log`, `logs/workspace_check.log` |
| CPU workspace tests | **1,327 passed / 0 failed / 142 ignored** (top-level test-binary summaries; includes 2 new ignored RTX tests) | `logs/workspace_cpu.log` |
| CUDA-linked workspace tests | **1,327 passed / 0 failed / 142 ignored** (separate fresh target dir, CUDA-enabled native libraries) | `logs/workspace_cuda_build.log` |
| RTX 3050 async consumer tests | **4 passed / 0 failed** (`cuda_external_experts_real`: 2 new async lifecycle/admission tests + 2 existing sync workload/validation tests; JSON evidence captured) | `logs/hw_cuda_external_experts_real.log` |
| Static analysis / formatting | `cargo clippy --workspace --all-targets --offline --locked` exit 0 with pre-existing warning classes only and no warning in new FC-ASYNC-02 code; scoped `rustfmt --check` on changed Rust files exit 0; `git diff --check` clean | `logs/clippy.log`, `logs/fmt_check.log`, `logs/diff_check.log` |
| Native verifier | `scripts/verify-native-r124.sh --root /var/tmp/forge-async02-native` exit 0 (pin, 30 files, hashes, CPU libs, CUDA artifact digest `a64c20eb...`, 7/7 required symbols, 172 sm_86 ELF entries) | `logs/verify_native.log`, `logs/native_cuda_sm86_elf.log` |
| Docs/index links | changed-doc relative links **0 missing**; no placeholder tokens | `logs/check_docs.log` |

### 5.1 RTX 3050 real provider-consumer observations

Both new RTX 3050 tests passed against the fresh candidate CUDA build:

- **Lifecycle/parity (`cuda_async_expert_transfer_tiny_qwen2moe_upload_lifecycle`):**
  model `qwen2moe ?B (guessed) all F32`; tensor
  `blk.0.ffn_gate_exps.weight` expert 0, 512 bytes; RAMforge policy job 1;
  provider contract version 1, runtime epoch 2, job id 1, generation 1, stream
  id 5, completion event id 7; `submitted_ns = 1798038222763321334`,
  `terminal_ns = 1798038222763398879` (67,545 ns separation, both Unix epoch);
  provider completed bytes 512, all provider/staging retentions released,
  device budget committed and then cleaned to zero; native resource registered
  `ExternalDevice` with `copied_bytes = 0`; explicit bind of uploaded expert 0
  and decode produced **`max |Δlogit| = 0.0`** versus normal GPU baseline,
  argmax token 18; cleanup `complete = true`; elapsed 42 ms.
- **Admission/budget rejections
  (`cuda_async_expert_transfer_admission_and_budget_rejections`):** exact
  512-byte device budget and 512-byte slice; one pending job admitted; pending
  limit rejection 1, staging limit rejection 1, device-budget rejection 1;
  surviving job/budget remained intact (`used = 512 B`); first job then
  completed; cleanup returned budget/reservations to 0 and `verify_accounting`
  passed; elapsed 412 ms.
- **Existing sync regression tests in the same file:** budget/validation
  rollback and 24-resource `tiny-qwen2moe` quiescent-boundary consumption
  (`30` consumptions, `15` consumed resources, `copied_bytes = 0`, parity GPU
  `0.0`, cleanup complete) both passed, showing the additive async adapter did
  not regress the synchronous R12.3 manager path.

## 6. Behavior classification

| Behavior | Classification |
|---|---|
| Provider FC-ASYNC-01 additive H2D job contract + FC-ASYNC-02 fixes (clock domain, pre-submit shutdown guard, non-wrapping id allocation, coherent accounting, view/publication exclusion, synthetic safety observation) | **Implemented + deterministic CPU tested + RTX 3050 hardware-tested at provider scope** (forgeCORE evidence) |
| RAMforge bounded async H2D consumer admission/budget/rejection policy, provider identity/accounting snapshot, cancel-unsupported report, cleanup refusal, explicit bind/cleanup orchestration | **Implemented + deterministic/adapter tested + RTX 3050 real provider-consumer tested** |
| End-to-end async upload correctness on `tiny-qwen2moe` F32 (uploaded expert bound and decoded logits parity) | **Hardware-validated on local RTX 3050** (`max |Δlogit| = 0.0`) |
| FC-N14/FC-N15 ExpertStreaming lifecycle hardening (including native patch 0010/0007) | **Implemented + provider deterministic/hardware tested; included in candidate manifest; not independently re-hardware-tested by RAMforge beyond candidate native build + existing workspace/sync tests** |
| RAMforge production pin/verifier/docs/native candidate adoption | **Integrated in this campaign** (code + native candidate build + verifier + workspace tests) |
| In-flight cancellation, device-loss recovery, live pipeline/prefetch/overlap scheduling, automatic publication, quantized/F16/BF16 async experts, borrowed host/D2H/D2D/H2H jobs, multi-GPU, performance improvement | **Unsupported / untested / out of scope** |
| Consumer post-submit fatal failure / device-loss hardware fault injection in RAMforge | **Fail-closed by source design; not hardware-injected in RAMforge tests** |
| Manual acceptance | **NOT TESTED** |

## 7. Limitations, risks and next justified milestone

- The validated path is a single-threaded owner/device F32 H2D upload into a
  registered external expert followed by explicit quiescent-boundary binding; it
  is not a background prefetch engine or overlapped decode pipeline.
- Completion requires caller polling/waiting; no wakeup/callback scheduler and
  no automatic cache eviction/replacement policy is implemented.
- Staging is charged against a RAMforge-only host staging byte limit and the
  separate `DeviceMemoryBudget`, not a process RSS/cgroup cap; pinned/device
  native allocations remain provider-owned facts.
- Provider failure/quarantine/latch paths are validated in forgeCORE test seams;
  RAMforge's consumer fail-closed branch for post-completion registration errors
  or provider query errors is source-reviewed but lacks a deterministic
  RAMforge-side fault-injection seam. A future test-only seam would require a
  bounded, provider-approved design and is not part of this campaign.
- Native `main` publication decision for forgeCORE and final Hub/project item
  synchronization are recorded in §8 and Hub; no force-push/history rewrite and
  no native upstream pin change occurred.
- **Next justified milestone (not authorized/started here):** a separately
  scoped, bounded transfer pipeline design/validation (owner-thread queue with
  explicit completion/publication boundary and failure/quarantine coverage)
  before any overlap or performance claim; device-loss/reset and cancellation
  semantics also require a separate contract decision.

## 8. Publication, synchronization and log index

- **forgeCORE provider publication:** branch `campaign/fc-async-01-expert-transfer`
  pushed at `692d6003f1ef6461106a968399090fa7bff758fb`; public `main`
  fast-forwarded from `a0a826abae9d2b7d087082cbdada5a8239b689ff` to the same
  `692d600...` (fast-forward only, no force-push or history rewrite). Remote
  refs confirmed branch and `main` both at `692d600...`; provider evidence is
  `docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md` in
  forgeCORE. Upstream native pin remains `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5`.
- **RAMforge publication state:** code commit `576991f16bd044b448ad41fb18c0982ab71cb7fc` on local `main`; this
  report/log/index commit follows immediately on `main` and is then pushed
  fast-forward to `origin/main` without force-push or history rewrite. The
  exact final RAMforge HEAD and forgeCORE/RAMforge issue/Project #6 links are
  recorded in Hub after publication; prior FC-N14/FC-N15 findings remain
  preserved as described in §2, and the canonical sibling native tree is the
  installed fresh candidate manifest build with the old tree retained in
  backup.
- **Coordination:** forgeCORE issue created for FC-ASYNC-02 provider
  assurance/publication; RAMforge issue created for FC-ASYNC-02 consumer
  integration/native adoption/validation; existing forgeCORE follow-up issue
  #14 receives a factual publication note for FC-N14/FC-N15; Project #6 README
  and items updated with commits, pin/manifest, validation evidence,
  limitations and next handoff. No Studio change.
- **Manual validation:** **NOT TESTED**. No pipeline/overlap/scheduler/
  prefetch/performance, in-flight cancellation, device-loss recovery,
  quantized async expert, real-model/NemoChonk or production-readiness claim.

Log files are under `logs/`.
