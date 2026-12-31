# FC-TRANSFER-LIFECYCLE consumer integration (campaign started 2026-12-31; validation completed 2027-01-01)

**Status:** implemented, validated on CPU, CUDA-linked builds and bounded RTX 3050
hardware, published; large-model/NemoChonk/performance/manual validation remains
**Deferred / Not tested**. No forgeCORE source, native patch series, canonical
native tree, Studio or replay patch was modified.

## 1. Provider revision and scope

RAMforge starts from public `d0dea00` and adopts public forgeCORE
`2be18b38a3416c02d064f03235defc17a16af0b1` in pin commit `1cb287a`
(`Cargo.toml`/`Cargo.lock`, revision contract and native verifier reference
digest; dependency contract 4/0). This revision is a descendant of the prior
`10ed781afb45f712b7628a8b024ed6c9d2a79a70` pin and exposes all three required
additive contracts:

- `GPU_CANCELLATION_CONTRACT_VERSION = 1` — `GpuCancellationOutcome`,
  `GpuCancellationRequest`, `GpuCancellableSubmission<T>`, cancellable
  submission methods, `request_cancel` across async handles and explicit
  caller abandonment for provider-scheduled transfer/expert-job handles;
- `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1` — `GpuOwnerRetirementQueue`,
  `GpuOwnerRetirementOutcome`, `GpuOwnerRetirementObservation` for owner-thread
  retirement of non-`Send` ggml-backed handles;
- `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1` — `GpuSessionRetirementObservation`
  and session `retirement_observation()` / `try_shutdown()` shutdown gating.

Intervening changes were examined, including FC-PAGED-KV-D09/D10 (bounded
transactional scratch-pool reuse and pressure-aware reclaim/retry) between the
prior and selected pins. Those additive APIs were integrated minimally:
`ForgeCoreSession` forwards `gpu_paged_kv_scratch_pool_observation` and
`set_gpu_paged_kv_scratch_cache_limit`; `CudaPagedKvManager::cleanup` disables
the idle scratch cache so released preimage buffers are destroyed before
verified zero-owned-bytes shutdown while active leases remain protected; paged
snapshots expose a `scratch_pool` mirror with D09/D10 counters. Without this,
the existing R15/m3 service cleanup tests failed with `owned=96` cached scratch
bytes on final cleanup; after integration all pass.

Native provenance is unchanged: llama.cpp/ggml `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16-patch / 30-file** manifest
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; the separated
validation tree's CUDA artifact SHA-256 is
`f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4` and the
unchanged native verifier exits 0. The canonical sibling native tree remains
the old 14-patch build and was not rebuilt or modified.

## 2. Implementation (commit `e1fa8cc`)

### 2.1 External-expert execution path (`cuda_external_experts.rs`)

`CudaExternalExpertManager` now integrates the cancellation/abandonment
contract into actual async expert-upload submission and lifecycle paths:

- cancellable slice and group submission APIs commit through provider
  `GpuCancellationRequest`/cancellable submission; cancellation that wins
  before the provider commit point releases temporary staging/device/budget
  resources, records no provider job and reports `CancelledBeforeSubmission`;
- `request_cancel` on a submitted job reports honest completion races
  (`CompletedBeforeCancellation`), non-interruptible pending work
  (`CancellationRequestedNotInterruptible`), and failed rollback/retained
  outcomes, mirrored as serializable `CudaCancellationOutcome`;
- `abandon_async_expert_transfer` supports standalone async uploads: pending
  provider completion returns `AbandonedPendingCompletion` and retains the
  provider job, staging owner, device owner and `DeviceMemoryBudget` charge
  until `poll_async_expert_transfers`/`cleanup` observes the provider terminal
  record through `GpuRuntime::expert_transfer_record`; cleanup refuses while
  abandoned work remains pending, and failure latches fail-closed
  restart-required state;
- grouped publication jobs reject independent abandonment with `InvalidState`
  to preserve the existing all-or-nothing group publication contract;
- lifecycle reports/stages/dispositions and snapshot/diagnostics expose
  running work, cancellation requested, non-interruptible pending,
  abandoned-retained, owner-thread drain pending, shutdown blocked,
  failed-retained/restart required and fully-released terminal states;
- all provider-retained failures remain budget/staging charged and fail closed;
  no claim is made that pending native CUDA work is interrupted.

### 2.2 Paged-KV execution path (`cuda_paged_kv.rs`, `forgecore.rs`)

`CudaPagedKvManager` integrates `GpuOwnerRetirementQueue` on model-level paged
copies:

- public `copy_block` creates an owned stream and delegates to private
  `copy_block_on_stream`; a copy completing within the wait timeout still
  retires through the queue (terminal completion releases retentions and the
  stream);
- a copy still pending at timeout returns `CopyPendingRetirement` and is stored
  with its owned stream, source/destination block ids and queue baselines; the
  reserved destination block, source/destination base `GpuBuffer` owners and
  device budget remain retained;
- premature release/reuse/eviction/cleanup of the pending source/destination
  blocks is refused with explicit pending-copy reasons; cleanup reports
  incomplete while pending; finalization occurs only after owner-thread drain
  proves `CompletedAndReleased` or `FailedRolledBackAndReleased` (rolling back
  the destination block), or remains fail-closed on `FailedRetained`;
- retryable `try_shutdown()` returns `Busy` while owner-thread drain/cleanup is
  still pending, `DeviceUnavailable` after fail-closed failed-retained/restart
  requirement, and `CleanupIncomplete` for remaining blocks/sequences/budget;
  state, pending handles, base owners and budget remain intact on refusal so
  the caller can retry on the same owner thread;
- `finalize_after_context_drop` retains pending/failed copies and base owners
  rather than finalizing unproven teardown;
- cleanup trims the D09/D10 idle scratch cache; snapshots expose `retirement`
  and `scratch_pool`; service status/diagnostics expose
  `cuda_paged_kv_retirement` and `cuda_paged_kv_diagnostics.retirement`;
  new errors map to service execution errors without losing detail;
- Context-created `GpuPagedKvCopyOperation` remains intentionally unassociated
  with a provider streaming-session tracker (provider owns this ownership
  contract; RAMforge retains base owner buffers and orders teardown);
- standalone provider `GpuPagedKv` session retirement uses
  `retirement_observation()`/`try_shutdown()`, surfaced by
  `R12GpuRuntime::probe_cuda_paged_kv` session fields.

### 2.3 Ownership split

RAMforge owns drain scheduling, cancellation policy, admission, budgets,
orchestration, cleanup sequencing and diagnostics. forgeCORE owns native
lifetime, synchronization, completion proofs, retention, owner-thread
retirement/quarantine and shutdown gating. No NemoChonk/model-name-specific
behavior was added; the integration is generic over the two execution paths.

## 3. Validation

### 3.1 CPU and static

| Check | Result |
|---|---|
| `cargo test -p ramforge-runtime --test forgecore_dependency_contract --offline --locked` | **PASS 4 / 0** (pin rev, cancellation/retirement/session contract versions, no local patch) |
| New unit tests (contained in workspace): cancellation mirror mapping/labels, lifecycle diagnostic serialization, paged retirement snapshot serialization/gates, paged scratch-pool snapshot serialization, service error mapping | **PASS** |
| `env -u FORGE_TEST_MODEL scripts/test.sh --workspace --offline --locked` (CPU native) | **PASS exit 0 — 1,430 passed / 0 failed / 165 ignored across 49 suites** |
| `cargo clippy --workspace --all-targets --offline --locked` | **PASS exit 0, 188 warning lines (down from 190 baseline; no new warnings in touched integration paths)** |
| `git diff --check` | **PASS** |
| `bash scripts/verify-native-r124.sh --root /var/tmp/ramforge-native-n50-cpu16 --expected-sha256 f5d3...27084c4` | **PASS exit 0** (pin, 16/30 patch state, source hashes, CPU libs, 3 additive symbols, CUDA artifact hash, 7 CUDA proc symbols) |
| Rustfmt | New test file and dependency-contract test formatted; full-repository/pre-existing formatting drift remains untouched (no claim of repository-wide rustfmt clean) |

### 3.2 CUDA-linked workspace and bounded RTX 3050

Environment: CUDA 13.5.37, driver 620.85.02, NVIDIA RTX 3050 Laptop GPU 4 GiB,
separated `/var/tmp/ramforge-native-n50-cpu16/build-cuda`, tiny fixtures only
(`tiny-llama.gguf` SHA-256 `eaa9b83d...`, `tiny-qwen2moe.gguf` SHA-256
`b9fdaf40...`), plus Qwen2.5-1.5B Q4_0 for the existing R15/m32 paged tests and
pythia-70m Q8_0 for the existing GPU service tests. No NemoChonk 95B, DeepSeek
or large-model run, no performance campaign, no desktop/unrelated GPU workload
was interrupted.

| Test | Result |
|---|---|
| `scripts/test.sh --workspace --offline --locked` with `FORGE_LLAMA_BUILD_DIR=build-cuda` | **PASS exit 0 — 1,430 passed / 0 failed / 165 ignored across 49 suites** |
| New `tests/fc_transfer_lifecycle_real.rs`: `cuda_async_expert_cancellation_and_abandonment_lifecycle`, `cuda_paged_session_owner_thread_retirement_busy_retry_and_base_buffer_lifetime` | **PASS 2 / 0** (pre-submission cancel; completion/pending cancellation honesty; 64 MiB abandonment retained, cleanup refused, drain to terminal release; 128 MiB K+V standalone copy pending queue, session retirement observation, Busy retry, base owner lifetime, drain/release, runtime stats 0) |
| New ignored lib test `gpu_paged_copy_owner_thread_retirement_retains_base_owners_until_retryable_drain` | **PASS 1 / 0** (large model-level copy pending retirement, pending-copy/owner retention, release refusal, blocked cleanup, Busy x3 retry, drain/release, terminal snapshot, runtime stats 0) |
| Existing `tests/cuda_external_experts_real.rs` all ignored | **PASS 6 / 0** (sync, async upload lifecycle, admission/budget rejections, group lifecycle/publication parity, post-submit registration-failure injection) |
| Existing `tests/cuda_paged_kv_m3_real.rs` all ignored | **PASS 6 / 0** (release completion/D2D copy, fork/COW rollback/ownership, service fork/COW/copy/release, finalize-after-drop, M3.1 admission) |
| Existing `cuda_paged_kv_real::cuda_paged_kv_tiny_qwen2moe_fixture_lifecycle` | **PASS 1 / 0** |
| Existing `cuda_paged_kv_real::cuda_paged_kv_r15_*` | **PASS 5 / 0** (Qwen2.5-1.5B Q4_0) |
| Existing `tests/cuda_paged_kv_m32_real.rs` | **PASS 4 / 0** (Qwen2.5-1.5B Q4_0) |
| Existing `tests/cuda_paged_kv_m33_real.rs` | **4 passed / 1 pre-existing failure** (`cuda_paged_kv_m33_qwen2moe_fixture_fork_cow_kv_dtypes` fails with `architecture 'qwen2moe' is not registered in RAMforge's capability registry`; same pre-existing service gate, unrelated to this change) |
| Existing `execution_session::tests::gpu_provider_paged_kv_checkpoints_fail_closed_without_corruption` | **PASS 1 / 0** (tiny-llama) |
| Existing GPU service tests `service_runs_on_cuda_with_native_placement`, `service_cancellation_works_on_cuda`, `repeated_gpu_load_unload_does_not_grow_buffers_unboundedly` | **PASS 1 / 1 / 1** (pythia-70m Q8_0) |

External logs, fixture/artifact hashes and verification notes:
`/home/neon/Documents/CODE LOCAL/forge/fc-transfer-lifecycle-evidence/`.

## 4. Ten-item status

| # | Item | Status |
|---|---|---|
| 1 | Live public state inspected; minimum verified forgeCORE revision selected; intervening changes (including D09/D10) examined and integrated as required | **PASS** |
| 2 | Dependency pin/lock/contract/verifier updated without forgeCORE/native/Studio edits | **PASS** (`1cb287a`, contract 4/0, native verifier exit 0) |
| 3 | External-expert cancellation/races/abandonment/drain integrated on real execution path with truthful disposition | **PASS** |
| 4 | Paged-KV owner-thread retirement, base `GpuBuffer` owner lifetime, premature-release/cleanup guards and retryable shutdown | **PASS** |
| 5 | Session-associated retirement observations and `Busy`/`DeviceUnavailable`/`CleanupIncomplete` fail-closed gates | **PASS** |
| 6 | Truthful diagnostics for running/cancellation/non-interruptible/abandoned/drain-pending/shutdown-blocked/failed-retained/terminal states | **PASS** |
| 7 | CPU/focused/workspace/Clippy/native-verifier validation | **PASS** (1,430/0/165 CPU and CUDA-linked; Clippy exit 0) |
| 8 | Bounded RTX 3050 validation on tiny fixtures | **PASS** (all targeted lifecycle/retirement/paged/service tests; one pre-existing m33 qwen2moe gate failure recorded) |
| 9 | Coherent commits, fast-forward publication, RAMforge issue/Project #6 item sync | **PASS** (implementation `e1fa8cc`, report commit follows; issue #64, Project item `PVTI_lAHOBCifs84BwXpczhW9Dfk` Done; fast-forward push to origin main) |
| 10 | NemoChonk 95B/DeepSeek/large-model performance/soak and manual validation | **DEFERRED / NOT TESTED** (out of authorized scope; not claimed) |

## 5. Next step toward real NemoChonk inference

The remaining integration gap toward real NemoChonk inference is the
callback-scoped provider async upload path used by `CudaDynamicExpertBridge`
for MXFP4 routed-expert demand. Next: verify the handle types owned by that
path, extend the same generic cancellation/owner-retirement/shutdown-gate and
diagnostic adoption there (no model-specific special cases), then run a
bounded actual-NemoChonk partial-GPU acceptance test inside the existing 4 GiB
RTX 3050 envelope with small context, deterministic output parity against the
bounded CPU baseline, forced pending-cancellation/abandonment and clean
shutdown/diagnostics. Full 95B/large-model and performance campaigns remain
separately gated and are not claimed here.
