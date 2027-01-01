# Dynamic-expert callback upload lifecycle integration and bounded NemoChonk acceptance (2027-01-01)

**Status:** implemented and validated on CPU, CUDA-linked builds and the RTX 3050;
bounded actual-NemoChonk partial-GPU acceptance passed; full-model/long-context/
performance/soak and manual validation remain **Deferred / Not tested**.

**Starting state:** RAMforge public `1ccd1c0b259238463c1fbd68a84f80cd558ee20d`;
forgeCORE pin `2be18b38a3416c02d064f03235defc17a16af0b1`; native upstream
`b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, unchanged 16-patch / 30-file
manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`;
separated validation tree CUDA artifact SHA-256
`f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4`.
No forgeCORE source, native patches, canonical native tree, Studio or replay
patches were modified.

## 1. Phase 1 — actual callback path ownership and thread-affinity map

| Element | Actual implementation / ownership |
|---|---|
| Callback entry | `CudaDynamicExpertBridge::install_on_session` calls `ForgeCoreSession::gpu_expert_streaming_open` then `set_gpu_expert_demand_handler`, installing `CudaDynamicExpertHandler` in the provider context's `GpuExpertObserverState`. Native/provider trampolines invoke `GpuExpertDemandHandler::on_expert_demand` synchronously on the decode/owner thread before routed `MUL_MAT_ID` and `on_expert_release` after the routed output or cancellation. |
| Callback execution handle | `GpuExpertDemandExecution<'a>` borrows `&'a mut ContextGpuExpertStreaming` and the raw context; it contains `PhantomData<&'a mut ()>` and store/RefCell state, is non-`Send`/`Sync`, and cannot escape the callback. The provider wraps every invocation in `catch_unwind` and always calls `cleanup_created()`/restores binding snapshots on handler error, panic, invalid window id or release return. |
| Handler | `Box<dyn GpuExpertDemandHandler>` lives inside the provider context (`RefCell`) on the owner thread; RAMforge never moves it or a `GpuExpertDemandExecution` across threads. The shared diagnostics table is behind `Arc<Mutex<_>>` with the owner `ThreadId` recorded; foreign-thread drain is rejected. |
| Existing callback upload handle (before change) | `GpuExpertDemandExecution::submit_provider_expert_upload` returned `GpuExpertPendingUpload { source: Option<GpuBuffer>, job: Option<GpuExpertTransferJob>, ... }`. Both owned handle types are provider runtime handles (`GpuBuffer` is retained inside the `Send` provider job; `GpuExpertTransferJob` is explicitly `Send` for provider background abandonment). The wrapper exposed only `snapshot`/`query`/`wait` and its `Drop` ultimately waits in `GpuExpertTransferJob::drop`; it had no cancellation, explicit abandonment, timeout, or job-identity access. |
| Provider operation/contracts | `GpuExpertTransferJob` (`GPU_EXPERT_TRANSFER_CONTRACT_VERSION=1`) owns retained source/destination `GpuBuffer` handles, native transfer operation, provider-owned stream and completion fence; `submit_expert_transfer_cancellable` accepts `GpuCancellationRequest` (`Arc<AtomicU8>`, cloneable/`Send`/`Sync`) and returns `GpuCancellableSubmission`; `request_cancel` returns explicit `GpuCancellationOutcome`; `abandon(self)` transfers a pending job to the existing provider background observer and retains endpoints/handles until terminal proof; terminal snapshots enter provider history (`expert_transfer_record(identity)`). |
| Staging / destination / source ownership | Before: provider wrapper allocated pinned staging internally; RAMforge owned target `GpuBuffer` and reserved host staging/device budgets. After integration: RAMforge allocates its own owned pinned staging `GpuBuffer` and target `GpuBuffer` (via callback execution allocation) and submits through public `GpuRuntime::submit_expert_transfer_cancellable`; the provider job retains its own source/destination endpoints and operation/fence until terminal proof; RAMforge retains wrapper staging, target owner, host staging reservation and device reservation in its pending upload table until terminal proof/drain. |
| Endpoint reservations / publication | Provider transfer validation requires owned `HostPinned` source, owned writable `DeviceLocal` destination with `view_count=0`/`release_eligible`, and reserves both endpoints; generic conflicting access/reuse is rejected while reserved. Registration/binding occurs only after completion proof; target device view is created only then. A failed/retained job never publishes target bytes. |
| Completion / synchronization proof | Provider `query`/`wait_timeout`/`wait` validates native transfer report against the job snapshot and completion fence; completion requires `Completed`, zero failed/unknown/inflight bytes, `source_retained=false`, `destination_retained=false`, `retentions_released=true` and exact identity/device/offset/byte length. RAMforge verifies these invariants before releasing wrapper staging/host staging budget and creating the target view. |
| Cancellation / abandonment | Pre-submission cancellation is checked in the `GpuCancellationRequest` commit point: provider returns `Cancelled(CancelledResourcesReleased)` with no provider job/accounting; RAMforge releases staging/target/budget. After commit, cancellation returns `CancellationRequestedNotInterruptible` (native CUDA copy is not interrupted) or `CompletedBeforeCancellation`/`FailedRetained` honestly; on non-interruptible pending cancellation (or callback failure while cancelling) RAMforge calls provider `abandon`, records provider identity, retains all wrapper/provider resources and returns from callback without releasing them. Owner-thread drain uses provider history; `FailedRetained` remains fail-closed/restart-required. |
| Callback return / deferred behavior | Normal success callbacks still complete all provider uploads before registering/binding/publishing (required for native correctness); error/cancellation callbacks can return while provider work remains pending. `CallbackActiveGuard` marks `CallbackReturnedWhilePending`, pending entries retain staging/target/budget, and `try_shutdown`/drain is retryable. Context/session drop triggers handler Drop (non-blocking drain + fail-closed retention), while pending ownership lives in bridge shared state so bridge shutdown can still observe terminal provider records on the owner thread. |
| Shutdown ordering | Session/handler Drop cannot release pending wrapper owners; bridge `drain_pending_provider_uploads`/`try_shutdown` requires owner thread, drains terminal provider records, releases wrapper staging/target/budget only after proof, returns `Busy` while pending/active, `DeviceUnavailable` after failed-retained/process-restart, and closes the expert manager only when clean. Service `unload_with_report` drops the session then retries `try_shutdown` for a bounded 2 s window before recording residual/error; `Drop` closes once. |
| Existing coverage before this change | FC-TRANSFER-LIFECYCLE contracts were integrated in `CudaExternalExpertManager` and `CudaPagedKvManager`; `CudaDynamicExpertHandler` used provider async H2D jobs but blocked in callback until all `wait()` calls, had no cancellation token/request/abandon/drain, and did not report per-upload callback lifecycle. The synchronous `upload_host_bytes` path also lacked per-upload lifecycle reports. |

## 2. Phase 2 — integration architecture and exact provider contracts

Implementation is in `crates/ramforge-runtime/src/cuda_dynamic_expert.rs`,
`gpu_execution.rs`, `inference_service.rs`, `lib.rs`, and
`tests/cuda_dynamic_expert_real.rs`. It remains generic across validated routed
dtypes/architectures; no NemoChonk-specific code path or model-name/fingerprint
condition was added.

- **Cancellation control:** additive `CudaDynamicExpertUploadCancellation`
  (`Clone`, `Send+Sync` atomic request/clear/is_requested) exposed via
  `CudaDynamicExpertBridge::provider_upload_cancellation`,
  `request_provider_upload_cancel`, `clear_provider_upload_cancel`. The handler
  checks the policy before provider submission (pre-cancelled
  `GpuCancellationRequest`) and while polling/waiting pending jobs.
- **Provider primitives used:** provider contracts
  `GPU_CANCELLATION_CONTRACT_VERSION=1`, `GPU_EXPERT_TRANSFER_CONTRACT_VERSION=1`;
  `GpuRuntime::allocate_host_pinned`, `GpuBuffer::write_host`,
  `GpuRuntime::submit_expert_transfer_cancellable`,
  `GpuCancellableSubmission`, `GpuCancellationRequest`,
  `GpuExpertTransferJob::{job_id, query, request_cancel, wait_timeout, wait,
  abandon, snapshot}`, `GpuRuntime::expert_transfer_record`,
  `GpuRuntime::expert_transfer_stats`, `GpuCancellationOutcome`. The callback
  execution's `allocate_device_buffer`, `device_view`,
  `register_expert_buffer`, `bind_expert_group`/`unbind_expert_group`,
  `release_expert_buffer_with_completion` remain the only native resource
  mutation path. No forgeCORE source was modified.
- **No duplicate retirement queue:** provider expert-transfer jobs are
  provider-scheduled `Send` handles, so provider `abandon` background observer +
  provider history is used for pending completion; RAMforge's own
  `GpuOwnerRetirementQueue` is still used only for non-`Send` paged-KV copy
  handles. The added pending-upload table is RAMforge policy/accounting/diagnostic
  bookkeeping, not a second retirement queue. Non-`Send` callback execution
  handles remain confined to callbacks; owner-thread drain is enforced.
- **Lifecycle records:** bounded (128) `CudaDynamicExpertCallbackUploadReport`
  history with stage/flags, plus additive stats and residual-state fields.
  Synchronous `upload_host_bytes` callback uploads also get reports
  (`SubmissionNotStarted`→`CompletionObserved`→`FullyReleasedTerminal` on
  resource release). Provider async uploads get provider identity and full
  cancellation/abandonment/drain transitions.
- **Shutdown:** `drain_pending_provider_uploads()` returns a bounded
  `CudaDynamicExpertCallbackUploadDrainReport`; `try_shutdown()` is retryable,
  returns `CudaDynamicExpertError::Busy` for pending owner-thread drain/active
  resources, `DeviceUnavailable` for failed-retained/process-restart, and closes
  the manager only when clean. `close()` delegates to `try_shutdown()`. Service
  unload uses a bounded retry loop over `try_shutdown()` and keeps residual
  diagnostics on failure; `gpu_execution` service residency now exposes
  `dynamic_expert_callback_uploads` alongside `dynamic_expert_stats`.

## 3. Phase 3 — truthful diagnostics and coverage

`CudaDynamicExpertStats` / `CudaDynamicExpertBridgeSnapshot` /
`CudaDynamicExpertResidualState` / `CudaDynamicExpertCallbackUploadReport`
distinguish: callback active; submission not started; upload submitted;
cancellation requested; non-interruptible upload pending; callback returned while
upload pending; abandoned and retained; owner-thread retirement pending;
completion observed; shutdown blocked; failed-retained/restart required; fully
released terminal. Accounting stays charged across pending states and is released
only after verified terminal completion/rollback; failed-retained keeps
staging/target/budget and latches restart-required/shutdown-blocked.

Focused tests added in `tests/cuda_dynamic_expert_real.rs`:
normal completion diagnostics/shutdown; repeated pre-submission cancellation;
large-slice pending non-interruptible cancellation → callback return while pending
→ abandonment/owner-thread drain → retryable shutdown plus budget reuse refusal
until terminal drain; concurrent cancellation race observing honest
pre-submission/completion-before/non-interruptible outcomes. Unit tests in
`cuda_dynamic_expert.rs` cover stage labels, report/drain serde, cancellation
handle independence, and residual/shutdown fields. Existing dynamic-expert tests
were preserved.

## 4. Phase 4 — validation results

Environment: RTX 3050 Laptop GPU 4 GiB (driver 620.85.02, CUDA 13.5.37),
separated native tree `/var/tmp/ramforge-native-n50-cpu16` (`build`,
`build-cuda`), tiny fixtures (`tiny-qwen2moe.gguf`
`b9fdaf407f1151ae707182986791e8e596bb818696df419527c770c57538bee8`,
`tiny-llama.gguf`
`eaa9b83d8275f3252954ce03b60bd0d3f465108b6a17fa4555d1099b39aa856a`),
external large-slice fixture
`/mnt/ssd-2tb/ramforge-fixtures/dynamic-qwen2moe-large64m.gguf` SHA-256
`33b2da1262d8de67a64da16001cb4a59e88700cc0b67cb0d221f468e2db030c8`
(generated deterministic Qwen2MoE, 2 layers, 2 experts, 64 MiB routed slices;
not committed).

| Stage | Result |
|---|---|
| CPU workspace (`scripts/test.sh --workspace --offline --locked`, CPU native) | **PASS — 1,434 passed / 0 failed / 169 ignored across 49 suites** (an earlier attempt hit the pre-existing flaky `expert_cache::concurrent_window_requests_share_manager_safely`; isolated rerun 3/3 passed and full rerun passed) |
| CUDA-linked workspace (`FORGE_LLAMA_BUILD_DIR=build-cuda`) | **PASS — 1,434 passed / 0 failed / 169 ignored across 49 suites** |
| Clippy (`cargo clippy --workspace --all-targets --offline --locked`) | **PASS exit 0 — 189 warning lines** (188 pre-existing baseline + 1 loop-index style lint in the new callback cleanup loop; no errors) |
| Dependency contract (`forgecore_dependency_contract`) | **PASS 4 / 0** |
| Native verifier | **PASS exit 0** (pin/patch/hash/CPU libs/additive symbols/CUDA artifact/7 proc symbols unchanged) |
| RTX new dynamic tests | **PASS** normal 1/1, pre-submission repeated 1/1, pending cancel/abandon/owner-thread drain + resource-retention/refusal 1/1, cancellation race honest outcomes 1/1 |
| RTX existing dynamic provider regressions | **PASS** callback streaming 1/1, provider async progress drain 1/1, adaptive provider async drain 1/1 |
| RTX FC-TRANSFER-LIFECYCLE regressions | **PASS** `fc_transfer_lifecycle_real` 2/2, manager pending retirement 1/1 |
| RTX paged/session/service regressions | **PASS** paged tiny lifecycle 1/1, session checkpoint GPU 1/1, GPU service placement/cancellation/repeated unload 1/1/1 |
| Existing dynamic service integration test with `qwen2moe` tiny fixture | Pre-existing unsupported `qwen2moe` capability-gate failure recorded (not changed by this milestone) |
| Real-model cancellation/abandonment on NemoChonk | **NOT APPLICABLE / DEFERRED** — actual model acceptance request completed normally; cancellation/abandonment ownership paths are covered on RTX fixtures; no forced interruption of the real-model request |
| NemoChonk 95B/large-model/long-context/performance/soak/manual validation | **DEFERRED / NOT TESTED** |

### Bounded actual NemoChonk acceptance attempt

Model: `/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards,
53,382,844,864 bytes, `nemochonk`, 1,048 tensors, 40 layers, 512 experts top-10,
MXFP4 routed experts, `tekken-num3`). Command (single fresh process, current
CUDA-linked binary SHA-256
`5229acd2315d403607c069bbfcd5b24779898ce8eaa013bbaf5cc368a4f02143`):

```text
ramforge serve /mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device gpu --gpu-auto-layers --gpu-expert-residency \
  --gpu-expert-strategy device-model-external-residency \
  --context 64 --threads 2 --batch 1 --ubatch 1 --ram 8G \
  --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
```

Guardful runner (180 s timeout, anonymous/host/GPU sampling; no breach): exit 0,
elapsed 35.852 s, `admitted_anonymous_bytes=1,798,944,768`, peak anon
`1,159,737,344` B, RSS file-backed peak `6,802,558,976` B, min host available
`8,297,967,616` B, GPU max used `3,230,662,656` B, min free `1,064,304,640` B
(79 samples), total GPU 4,294,967,296 B.

- **Admission/placement:** `admitted`, 4 requested/effective GPU layers
  (`gpu_transformer_layers=3`, `cpu_transformer_layers=37`, output `gpu`),
  observed GPU model `2,962,793,344` B + context `5,326,848` B + compute
  `2,044,032` B = `2,970,164,224` B, `within_admission=true`,
  `expert_residency_strategy=device_model_external_residency`. This is partial
  GPU offload (full model cannot fit 4 GiB VRAM; no full-GPU claim).
- **Actual dynamic MXFP4 expert path:** `CudaDynamicExpertBridge` provider async
  enabled; 280 demand windows (280 success, 0 failure; 270 CPU-layer skip
  windows), 200 provider H2D jobs submitted/completed
  (`334,233,600` B submitted/completed), 0 failed, max pending 4 (limit 4), 160
  progress polls/reaped, 0 blocking drains, 10 publication groups completed/0
  failed, 200 callback uploads submission-not-started/submitted/completion-
  observed/fully-released-terminal, 0 pending/abandoned/failed/shutdown-blocked,
  0 outstanding device/host-staging/pending-release/active windows, native
  consume 200 and `native_copied_bytes_total=0`. Last 128 bounded callback
  reports all `fully_released_terminal`.
- **Inference outputs and accounting:** explicit prompt `[1]` max 2 greedy →
  token IDs `[1035,1032]`, text `"# "`, 1 prompt token / 2 generated,
  stop `max_tokens`, 11.24 s; text prompt `café naïve — résumé` (7 native
  tokens) max 2 greedy → token IDs `[1266,1035]`, text `"\n\n#"`, 7/2 tokens,
  stop `max_tokens`, 16.11 s. Both match the previously published bounded CPU
  reference token-for-token at this two-token scope; no exact logits/vector
  parity or quality/performance claim is made.
- **Clean retirement/unload:** `unload` returned `state_after=terminated`,
  model/session/tokenizer absent, mappings `3 → 0` (`50,400,792,576 → 0` mapped
  bytes), `errors=[]`, residual state all zero/clear, `process_restart_required=false`,
  final status terminated/IDs null/errors `[]`; model file sizes/mtimes
  unchanged; no leftover `ramforge serve` process.

## 5. Phase 5 — NemoChonk readiness assessment

- **Does the MXFP4 expert path use the integrated bridge?** Yes when configured
  with `--gpu-expert-strategy device-model-external-residency` (or
  `--gpu-expert-auto-layers --gpu-expert-residency` with that strategy): the
  service creates `CudaDynamicExpertBridge` with provider async transfers for
  MoE models, and `validated_cuda_routed_dtype` accepts `DType::MXFP4`
  (`ggml_type=39`, 32×4×8 block geometry, 68 B per expert slice per tensor;
  136 B across up/down). The default strategy `host-resident-moe-cache` uses the
  native MoE cache and does not exercise dynamic external upload; both are
  generic strategy choices, not model-name special cases.
- **Constraints:** partial GPU placement mandatory (53.38 GB model vs 4 GiB
  VRAM; 4/41 layers selected); MXFP4 routed tensors supported; CPU layers use
  native file-backed mmap fallback; admission accounting includes device budget
  (256 MiB external expert allowance), host cache/staging/runtime/headroom
  (1.8 GiB admitted anon), and safety headroom; minimum practical settings are
  context 64 (effective native 256), batch/ubatch 1, seq 1, threads 2, F16 KV,
  flash off, greedy, max 2 tokens. Native device model materializes offloaded
  layer routed experts (~1.7 GB for layer 37) in addition to the bounded external
  buffers; full-GPU/DeepSeek-scale/large-batch implementations are not claimed.
- **CPU reference / determinism:** bounded CPU reference outputs from the
  published N3/FC-ASYNC-04/FC-ASYNC-05 evidence are `[1035,1032] "# "` and
  `[1266,1035] "\n\n#"`; the current GPU run matched exactly at token/text
  scope. Prior FC-ASYNC-05 evidence records near-but-not-exact full logit
  vectors between CPU and GPU quantized kernels, so parity is deterministic
  token/text parity at the bounded two-token scope, not exact vector parity.
- **Resource-safe feasibility:** current free VRAM was 3,669 MiB before the run
  (after an unrelated GPU workload exited); an unrelated NemoChonk process was
  observed occupying ~3.3 GiB earlier and was not interrupted. The run only
  proceeded after sufficient VRAM was free and completed within the 4 GiB
  envelope; no forced admission, eviction or repeated failed allocation was
  used.

## 6. Phase 6 — completion report items and statuses

1. **Initial/final repository state — PASS.** Start `1ccd1c0`; final commits and
   fast-forward publication are recorded in the final report/evidence; worktree
   clean after docs commit.
2. **Callback-scoped ownership/thread-affinity findings — PASS.** See §1:
   non-`Send` borrowed `GpuExpertDemandExecution<'_>` confined to callback;
   provider-scheduled `Send` job/staging/target handles managed on owner thread;
   wrapper API gap documented as forgeCORE issue #37 handoff.
3. **Lifecycle integration architecture — PASS.** Raw provider lifecycle on the
   callback path, bounded pending policy/accounting, no duplicate retirement
   queue, owner-thread drain, retryable bridge/service shutdown, generic
   sync/provider paths, no model-specific logic.
4. **Exact provider contracts/APIs — PASS.** See §2 and §1; pinned forgeCORE
   `2be18b3` unchanged.
5. **Cancellation/completion/abandonment/shutdown behavior — PASS (fixtures) /
   NOT APPLICABLE (real-model forced interruption).** Pre-submit cancel,
   completion-before-cancel race, non-interruptible pending request, provider
   abandonment, callback return while pending, owner-thread drain, retryable
   `Busy` and `DeviceUnavailable` gates, clean terminal release.
6. **Diagnostics/resource accounting — PASS.** Per-upload stages/flags/history
   plus additive stats/residual/service JSON diagnostics; budgets retained while
   pending and reclaimed only after terminal proof; failed-retained fail-closed.
7. **CPU/CUDA-linked/RTX results — PASS.** CPU/CUDA-linked workspace
   1,434/0/169 each; Clippy exit 0; dependency contract 4/0; focused RTX tests
   all pass as tabulated above.
8. **Actual NemoChonk loading/inference — PASS (bounded partial-GPU, 2 tokens).**
   Exit 0, placement/admission within bounds, real MXFP4 dynamic uploads
   200/200, both reference outputs matched, clean unload/accounting.
9. **Exact blockers/limitations — PASS (declared).** Full NemoChonk/DeepSeek/
   large-model, long-context, performance/soak, exact logits parity, quantized
   other-than-MXFP4/F32 dynamic fixture coverage, and forced real-model
   cancellation/abandonment injection remain untested; provider wrapper API gap
   handed off as forgeCORE issue #37; canonical sibling native tree remains old
   14-patch and was not rebuilt.
10. **Commits/public state/evidence/Hub — PASS.** Implementation commit
    `5bc77b55cdebb66705045de711d5699fba389582` on public baseline `1ccd1c0`;
    report/docs commit follows on `main`; RAMforge issue #65 / Project #6 item
    `PVTI_lAHOBCifs84BwXpczhW9rd8`; forgeCORE handoff #37; evidence logs and
    publication file under `/home/neon/Documents/CODE LOCAL/forge/dynamic-expert-lifecycle-evidence/`.
11. **Recommended next engineering milestone — DEFERRED/DEFINED as proposal:**
    optional provider wrapper lifecycle API (forgeCORE #37), then a separately
    authorized long-context/sustained NemoChonk GPU campaign and targeted
    real-model cancellation/abandonment injection; immediate next engineering
    step recommended is to consume the provider wrapper lifecycle surface once
    available and remove the RAMforge callback-scoped staging/submit bypass
    without changing ownership semantics. No speculative scheduler/prefetch or
    non-callback path work is proposed.

## 7. Evidence locations

- Repo report: this file.
- External logs/evidence: `/home/neon/Documents/CODE LOCAL/forge/dynamic-expert-lifecycle-evidence/`
  (`logs/`, `nemochonk/`, `verification/`, `README.md`).
- Large fixture: `/mnt/ssd-2tb/ramforge-fixtures/dynamic-qwen2moe-large64m.gguf`
  (not committed; SHA-256 recorded in evidence).
- Provider handoff: https://github.com/NeonMC23/forgeCORE/issues/37
