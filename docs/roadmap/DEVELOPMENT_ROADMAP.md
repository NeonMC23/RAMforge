# RAMforge Development Roadmap

Status: canonical roadmap and persistent TODO
Last consolidated: 2026-12-06
Last R9 update: 2026-12-07
Last R10 planning: 2026-12-07
Last R10 implementation: 2026-12-07
Last R15 update: 2026-12-18
Last M3.4 update: 2026-12-18
Last NIGHT-CUDA-DEMAND-STREAMING update: 2026-12-19
Last REAL-MOE-CUDA-VALIDATION update: 2026-12-19
Last ENGINEERING-STABILIZATION-HARMONIZATION update: 2026-12-19
Last ASYNC-PIPELINE-ARCHITECTURE-DESIGN update: 2026-12-19
Last N0-NEMOCHONK-TARGET-CHARACTERIZATION update: 2026-12-20
Last N1-GENERALIZED-METADATA-ADMISSION-HARDENING update: 2026-12-20
Last N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN update: 2026-12-20
Last N2-R-BOUNDED-CPU-EXECUTION-FOUNDATIONS update: 2026-12-22
Last N2-I-PROVIDER-READINESS update: 2026-12-22
Last M5-BOUNDED-CPU-RUNTIME-SAFETY-CLOSURE update: 2026-12-22
Last M1-M4-NEMOCHONK-NATIVE-READINESS update: 2026-12-22
Last M1-FOLLOWUP-N2.2-TRACKING update: 2026-12-22
Last M1-N2.2-DELIVERY-REASSESSMENT update: 2026-12-22
Last M1-B13531-CONSUMER-REVIEW update: 2026-12-22
Last M1-N2.3-CONSUMER-REVIEW update: 2026-12-22
Last M1-N2.3-ADOPTION update: 2026-12-22
Last M2A-NEMOCHONK-BOUNDED-CPU-LOAD update: 2026-12-23
Last M3B-NEMOCHONK-NATIVE-BRINGUP-AND-READINESS-CONVERGENCE update: 2026-12-23
Last N4-NEMOCHONK-EXECUTION-READINESS-AND-RUNTIME-CONTRACT-CONVERGENCE update: 2026-12-23
Last FC-ASYNC-02-ASYNC-EXPERT-TRANSFER-CONSUMER-INTEGRATION update: 2026-12-23
Last N3-NEMOCHONK-FIRST-BOUNDED-INFERENCE-AND-RUNTIME-VALIDATION update: 2026-12-23
Last FC-ASYNC-03-TRANSFER-PIPELINE-SEMANTICS-AND-FAILURE-ASSURANCE update: 2026-12-23
Last FC-ASYNC-04-MOE-RUNTIME-READINESS-AND-FIRST-REAL-INFERENCE update: 2026-12-23
Last N3.1-BOUNDED-GENERATION-RUNTIME-STABILITY-AND-GENERALIZED-CAPABILITIES update: 2026-12-23
Last N3.2-SUSTAINED-EXECUTION-RUNTIME-RESILIENCE-AND-GENERALIZED-MODEL-EXECUTION update: 2026-12-23
Last N3.3-PRACTICAL-INFERENCE-PERFORMANCE-AND-RUNTIME-OPTIMIZATION update: 2026-12-23
Last N3.4-EXECUTION-GUARD-OPTIMIZATION-HYBRID-GPU-PERFORMANCE-AND-ADAPTIVE-RUNTIME-POLICY update: 2026-12-23
Last N7.0-RESOURCE-AWARE-RUNTIME-SCHEDULING update: 2027-01-01
Last DYNAMIC-EXPERT-UPLOAD-LIFECYCLE-INTEGRATION update: 2027-01-01
Last FC-MOE-RESIDENCY-EFFICIENCY update: 2027-01-01
Last FC-PRACTICAL-NEMOCHONK-HYBRID-INFERENCE update: 2027-01-01
Last FC-TRANSFER-LIFECYCLE-CONSUMER-INTEGRATION update: 2026-12-31
Last GPU-VALIDATION-CAMPAIGN-G1-G4 update: 2026-12-31
Last N6.0-CPU-VALIDATION-CAMPAIGN update: 2026-12-31
Last N6.0-SESSION-CHECKPOINTS-AND-CONTEXT-BRANCH update: 2026-12-31
Last FC-PAGED-KV-COMPILE-RECOVERY-AND-N5-INTEGRATION update: 2026-12-31
Last N5.0-BOUNDED-REQUEST-SCHEDULER update: 2026-12-28
Last FC-PAGED-KV-NATIVE-TRANSACTION-ADOPTION update: 2026-12-28
Last N4.0-N4.1-VALIDATION-CAMPAIGN update: 2026-12-28
Last N4.1-BOUNDED-EXECUTIONSESSION-PROTOCOL update: 2026-12-28
Last N4.0-REPRODUCIBLE-BOUNDED-REQUEST-CONTRACT-AND-LOCAL-SERVICE-EXPOSURE update: 2026-12-28
Last N3.9-PREDICTIVE-RESIDENCY-CACHE-EFFICIENCY-AND-SUSTAINED-THROUGHPUT update: 2026-12-27
Last N3.8-EVIDENCE-DRIVEN-ADAPTIVE-EXECUTION-AND-RESIDENCY-OPTIMIZATION update: 2026-12-25
Last N3.7-SUSTAINED-HYBRID-EXECUTION-RESIDENCY-INTELLIGENCE-AND-ASYNCHRONOUS-PROGRESS update: 2026-12-25
Last N3.6-END-TO-END-HYBRID-EXECUTION-PIPELINE-AND-EXPERT-RESIDENCY-ORCHESTRATION update: 2026-12-24
Last N3.5-CROSS-REPOSITORY-RUNTIME-CONTRACT-RECONCILIATION-AND-HYBRID-EXECUTION-CONSOLIDATION update: 2026-12-24
Last FC-ASYNC-05-GENERIC-GPU-MOE-EXECUTION-AND-EXPERT-RESIDENCY update: 2026-12-23
Last FC-ASYNC-06-HOST-RESIDENT-EXPERT-MEMORY-AND-SUSTAINED-INFERENCE update: 2026-12-23
Native pin: `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (forgeCORE 16-patch / 30-file series; manifest SHA-256 `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; patches 0015 atomic populated paged-KV fork + 0016 atomic model-level expert group bind/replace/unbind; separated 16-patch CPU tree verified exit 0 in compile-recovery validation, canonical native tree still old 14-patch build, CUDA rebuild/digest deferred)
forgeCORE: `2be18b38a3416c02d064f03235defc17a16af0b1` (descendant of FC-PAGED-KV D08/B3 + issue #25 compile correction adding FC-TRANSFER-LIFECYCLE exclusive endpoint reservation/timeout checks, FC-TRANSFER-CANCELLATION `GPU_CANCELLATION_CONTRACT_VERSION=1` pre-submission cancel + honest non-interruptible `request_cancel` + explicit transfer/expert-job abandonment, FC-TRANSFER-RETIREMENT `GPU_OWNER_RETIREMENT_CONTRACT_VERSION=1` `GpuOwnerRetirementQueue` for non-`Send` handles, FC-SESSION-RETIREMENT `GPU_SESSION_RETIREMENT_CONTRACT_VERSION=1` session `retirement_observation`/`try_shutdown` gating, and FC-CONTEXT-RETIREMENT caller-owned Context paged-copy ownership; RAMforge adoption commit `1cb287a` + consumer integration on the unchanged native `b13531` + 16-patch/30-file manifest; bounded CPU/CUDA-linked/RTX 3050 validation passed. Earlier `10ed781...` / `3c8a75c`, FC-ASYNC-06 `fce6ffce...` / native 14/30, FC-ASYNC-05 `391c627`, FC-ASYNC-03 `666ffa94`, FC-ASYNC-02 `692d600`, N2.3 `8fe14e3`, public `a0a826a`, NIGHT-CUDA `55166f9`, R14 `52dd15a...`, M1/M2 `c7d80731...` historical)
Root forge: `1ff9cda`

This document is the single source of truth for RAMforge's current state,
development sequence, validated capabilities, remaining work, dependencies and
long-term engineering intent. It must remain usable by a new contributor
without access to historical conversations.

> **FC MoE residency efficiency — request-bounded adaptive GPU/MoE context sizing (2027-01-01 — bounded RTX 3050 PASSED; deterministic I/O reduction, modest noisy-host timing gain):** on public baseline `8b60d14` with unchanged forgeCORE `2be18b38...` / native `b13531` 16-patch manifest / CUDA `f5d3ea18...`, generic model-agnostic `InferenceService::with_adaptive_gpu_context()` (enabled by `serve`) sizes GPU host-resident automatic-cache sessions to the native 256-cell minimum when admission preserves loaded placement, grows on demand in 256-token steps up to configured `--context` max before generation, falls back full-context on placement/admission incompatibility, and reports configured max vs active effective context honestly. No VRAM limit increase, additional GPU layers, priority change or model/expert/layer special case; no forgeCORE/native/lockfile change. Trace evidence (3,584 records) reproduces 10,807 hits/26,962 misses/85,941.38 MiB I/O at 253 slots, near-optimum online replacement (static top-k 10,799) and capacity pressure (280 selections/token, 20,523 re-misses/63.88 GiB); cache target 942,538,752 B was short 93,544,064 B at 8192 context due to state pressure. RTX 3050 16+128 acceptance: identical IDs/text; cache 848,994,688/253→942,538,752 B/281 slots (target completed), hits 10,807→11,505, misses 24,753→24,055, direct I/O 85,941.38→83,716.50 MiB (−2.59%), observed GPU 3,395,723,264 B within 3,714,033,280 B admitted, peak GPU 3,666,870,272 vs 3,654,287,360 B (+12.6 MB; >256 MiB free), RSS ~878 MB neutral; pooled five paired runs mean decode −2.29%/median −2.81%/tok/s +2.36% (final-only 3 pairs mixed under shared-host outlier; deterministic counters primary). 301-token growth 256→512, bounded generation, unload/reload, context-limit-256 recovery, cancellation 0.475 s, DeepSeek 8192 fallback 20/28 & 256 28/28 identical, external 4/41 unchanged all pass; check/clippy exit 0 (0 errors/189 pre-existing warnings), targeted 2/0, workspace lib 1,328/0/8 pre-rebase and 1,338/0/8 after rebase onto concurrent N7.0 `6a5c276c` (post-rebase check/Clippy exit 0; rebuilt `bc2464ed…`; hardware evidence on pre-rebase `bf09f55d…`), native verifier exit 0. Report `docs/research/FC_MOE_RESIDENCY_EFFICIENCY_2027-01-01/README.md`; issue #67. Limits: modest noisy-host wall gain, bounded by 256-cell minimum & one-token cache target; no production/quality/full-GPU/long-context/soak/manual claim.

> **N7.0 resource-aware runtime scheduling (2027-01-01 — PARTIALLY VALIDATED: CPU/CUDA-linked/protocol PASS; RTX partial/inconclusive due unrelated GPU pressure):** on public baseline `8b60d149` (fast-forwarded from expected `3417347`; forgeCORE `2be18b3`, native `b13531` 16/30 unchanged), `RequestScheduler` adds logic-only per-request reservation envelopes derived from existing `GenerationResourceLimits`/effective bounded-CPU limits, derived outstanding totals, host/device observations from existing generation/GPU admission/residency/`DeviceMemoryBudget` state, atomic check-and-reserve admission, stale/malformed/unavailable/over-capacity fail-closed behavior, policy-order waiting reservation/reconciliation, selection revalidation, terminal/failure/transport release with unreleased-terminal protection, additive diagnostics/error kinds and queued-deferred service retry; existing FIFO/fair-share/deadline/cancel/session/bypass compatibility preserved. Validation campaign results: check/CLI build/Clippy exit 0 (189 warning lines, no new N7.0 warning classes after cleanup), focused scheduler 20/20 + service_server 13/13, dependency contract 4/4, CPU workspace **1,445/0/169 across 49 suites**, CUDA-linked workspace **1,445/0/169 across 49 suites**, N5/N4/N6 protocol **100/124/105**, native verifier exit 0; validation cleanup commit `3f60bf4` (6 Clippy findings cleared, N7 formatting, malformed/device-drop/cancel/shutdown tests added), implementation `bd13ef9`. RTX first bounded run passed 17 checks then hit a harness-only `wait_terminal` error; fixed harness rerun blocked by unrelated NemoChonk process occupying ~3.46–3.50 GiB of 4 GiB RTX 3050 (~288–330 MiB free) and was not interrupted — remaining RTX checks are **INCONCLUSIVE/BLOCKED, not a pass**; no performance/hardware-ready claim. Report `docs/research/N7_0_RESOURCE_AWARE_RUNTIME_SCHEDULING_2027-01-01/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/n7-validation-evidence/`; RAMforge issue #66 / Project #6 item `PVTI_lAHOBCifs84BwXpczhXET6E` open Review; no forgeCORE/native/Studio change or new provider handoff.

> **Dynamic-expert callback upload lifecycle integration and bounded NemoChonk acceptance (2027-01-01 — CPU/CUDA-linked/RTX 3050 PASSED; actual NemoChonk partial-GPU acceptance PASSED; full-model/performance deferred):** RAMforge-only runtime integration on public `1ccd1c0`, forgeCORE `2be18b3`, native `b13531` + 16-patch/30-file manifest unchanged. `CudaDynamicExpertHandler` provider-async callback path now uses `GpuRuntime::submit_expert_transfer_cancellable` with RAMforge-owned pinned staging and target owners, raw `Send` provider job lifecycle on the owner thread, `request_cancel` outcomes (`CancelledBeforeSubmission`/`CancelledResourcesReleased`, `CancellationRequestedNotInterruptible`, `CompletedBeforeCancellation`, `FailedRetained`), provider `abandon` with terminal-record owner-thread drain (`drain_pending_provider_uploads`), retained staging/target/budget until proof, bounded per-upload lifecycle reports and additive stats/residual/service `gpu_execution` diagnostics, and retryable `CudaDynamicExpertBridge::try_shutdown()` (`Busy` pending/active, `DeviceUnavailable` failed-retained/restart-required, manager close only when clean); service unload retries bounded `try_shutdown`; sync uploads also emit lifecycle reports. Non-`Send` `GpuExpertDemandExecution<'_>` remains callback-confined; no duplicate retirement queue (provider-scheduled `Send` jobs use provider abandonment/history; `GpuOwnerRetirementQueue` remains paged-KV); no model-specific logic; no forgeCORE/native/Studio change. Provider wrapper API gap (`GpuExpertPendingUpload` lacks cancellation/abandon/job identity) handed off as forgeCORE #37. Validation: CPU and CUDA-linked workspaces **1,434/0/169 across 49 suites** each; Clippy exit 0; dependency contract 4/0; native verifier exit 0; RTX 3050 new normal/pre-cancel/pending cancel+abandon+drain+budget-reuse-refusal/race tests plus existing dynamic provider, FC-TRANSFER-LIFECYCLE, paged, session-checkpoint and GPU service regressions pass (one pre-existing unsupported `qwen2moe` service-gate failure recorded). Bounded actual NemoChonk acceptance: exit 0, guard no breach, 4 GPU layers (3 transformer + output) admitted within 4 GiB envelope, 200/200 provider H2D jobs and 200 terminal callback upload reports, 10 publication groups/0 failures, outputs `[1035,1032]` `"# "` and `[1266,1035]` `"\n\n#"` matching CPU reference at two-token scope, unload `errors=[]` mappings 3→0 residual clean, model file stat unchanged. Full 95B/long-context/performance/soak/manual and forced real-model cancellation/abandonment injection remain deferred/not tested. Report `docs/research/DYNAMIC_EXPERT_UPLOAD_LIFECYCLE_INTEGRATION_2027-01-01/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/dynamic-expert-lifecycle-evidence/`; RAMforge issue #65 / Project #6 item `PVTI_lAHOBCifs84BwXpczhW9rd8`; forgeCORE handoff #37.

> **FC-TRANSFER-LIFECYCLE consumer integration (campaign 2026-12-31, validation completed 2027-01-01 — CPU/CUDA-linked/RTX 3050 PASSED; large-model/performance/manual deferred):** selected public forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1` (pin `1cb287a`, implementation `e1fa8cc`; descendant of `10ed781...`; unchanged native `b13531` + 16-patch/30-file manifest `68576294...`, separated CUDA artifact `f5d3ea18...`). Integrated additive `GPU_CANCELLATION_CONTRACT_VERSION=1` (cancellable submission, pre-submission cleanup, honest completion-race/non-interruptible outcomes, standalone abandonment with retained budget/staging/owner until provider-terminal drain; grouped jobs reject independent abandonment), `GPU_OWNER_RETIREMENT_CONTRACT_VERSION=1` (paged copies retired through `GpuOwnerRetirementQueue`: pending stream/reserved destination/base owner `GpuBuffer`/budget retained, release/reuse/cleanup guarded, drain-proof finalization) and `GPU_SESSION_RETIREMENT_CONTRACT_VERSION=1` (standalone provider `GpuPagedKv` `retirement_observation()`/`try_shutdown()` in probes/tests; Context copies remain caller-owned/unassociated). Also integrated intervening D09/D10 scratch-pool cache APIs (cleanup trims cache, snapshot exposes counters) after regression tests exposed cached scratch bytes at shutdown. Retryable manager `try_shutdown()` maps pending drain to `Busy`, failed-retained to `DeviceUnavailable`/restart-required and remaining state to `CleanupIncomplete`; snapshots/service diagnostics expose retirement and scratch-pool fields. Validation: dependency contract 4/0; CPU workspace **1,430/0/165 across 49 suites**; CUDA-linked workspace **1,430/0/165 across 49 suites**; Clippy exit 0/188 warning lines, no new warnings in touched paths; native verifier exit 0; RTX 3050 tiny-fixture `fc_transfer_lifecycle_real` 2/2, manager pending retirement 1/1, `cuda_external_experts_real` 6/6, `cuda_paged_kv_m3_real` 6/6, tiny-Qwen2-MoE lifecycle 1/1, R15 5/5, m32 4/4, session checkpoint 1/1, GPU service 3/3; m33 4/5 with one pre-existing unsupported `qwen2moe` service-gate failure. No forgeCORE/native/Studio/replay-patch change; no NemoChonk 95B/DeepSeek/large-model/performance/soak/manual claim. Report `docs/research/FC_TRANSFER_LIFECYCLE_CONSUMER_INTEGRATION_2026-12-31/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/fc-transfer-lifecycle-evidence/`; issue #64 / Project #6 item `PVTI_lAHOBCifs84BwXpczhW9Dfk` Done. Next step: extend generic gates to callback-scoped `CudaDynamicExpertBridge` provider async uploads used by real NemoChonk MXFP4 demand, then bounded actual-NemoChonk partial-GPU acceptance (4 GiB envelope, small context, parity/cancel/shutdown).

> **FC practical NemoChonk hybrid inference (2027-01-01 — bounded RTX 3050 PASSED; long-context/soak/manual deferred):** on public main `1ccd1c0` with unchanged forgeCORE `2be18b38...`/native `b13531` 16-patch manifest/CUDA `f5d3ea18...`, generic `serve` default batching selects 16/16 for host-resident automatic MoE cache and 1/1 for external device-model residency only when `--batch`/`--ubatch` are unspecified (explicit preserved; batch 17 fail-closed). Real NemoChonk 16-token prompt + 128 tokens generated identical text/IDs to baseline/explicit-16/16 at 4.549 s prompt / 46.832 s decode (2.712 tok/s), storage 93.457 GB, direct I/O 85,941.38 MiB, cache 848,994,688 B / 253 slots, 38/41 layers, 56 routed host tensors (47,915,728,896 B) + 536 MoE-only host tensors verified, observed GPU 3,383,304,192 B within 3,770,023,936 B admission, peak GPU 3,654,287,360 B, clean unload 4→0. Cancellation (0.443 s), stochastic/top_k=1/invalid-recovery sampling, context-256 termination/recovery, DeepSeek 28/28 cache 984,023,040 B identical output, external 4/41 cache 0 identical output all passed. targeted new CLI test 1/0; CLI unit 5/0 + lib 46/0; core lib 159/0; CLI integration 30/0/76 ignored across 8 binaries; cargo check/clippy workspace all-targets exit 0 (Clippy 188 pre-existing warning lines, 0 errors); workspace --lib suites 1,322/0/8 across 3 suites; native verifier exit 0; bounded RTX 3050 acceptance/regressions passed; full all-target integration invocation not completed under host link contention. Bottleneck: 28 routed layers × 10 experts vs 253 slots (~1.8% of 14,336 layer-expert slots), 85.9 GiB I/O for 144 tokens; working-set-first ~1.8% decode gain (slower 62-prompt) so balanced default retained; no quality/full-GPU/long-context/soak/manual claim. Report `docs/research/FC_PRACTICAL_NEMOCHONK_HYBRID_INFERENCE_2027-01-01/README.md`.

> **GPU validation campaign G1–G4 (2026-12-31, PASSED on RTX 3050; large-model/performance deferred):** on starting public RAMforge `9bf5de8` with unchanged forgeCORE `10ed781...` and native `b13531` + 16-patch/30-file manifest `68576294...`, fresh `build-cuda` (CUDA 13.5.37, artifact SHA-256 `f5d3ea18...`) verified G1 preflight/runtime smoke/artifact+load (CUDA0+CPU). **G2 PASS required native lifecycle** (`gpu_foundation_cuda` 7/0, `cuda_async_real` 3/0, `cuda_deferred_release_real` 2/0, `cuda_paged_kv_ownership_real` 6/0); supplementary forgeCORE `cuda_expert_transfer_real` had an intermittent failure (2 fails/3 runs) handed off as forgeCORE #34. **G3 PASS** GPU serve 34/34 JSON-lines + `--gpu-expert-residency` admission 23/23 + existing GPU tests 3/3, clean unload/VRAM baseline. **G4 PASS** supported GPU contiguous checkpoint branching 41/41 (9-token full prefix reuse, fresh GPU baseline parity), provider-owned CUDA paged-KV checkpoint fail-closed GPU test 1/0 (commit `8f0449b`, state/accounting/cleanup intact), tiny-Qwen2-MoE paged-KV lifecycle 1/0. Final workspace 1,424/0/162; Clippy 0 errors/190 warnings; rustfmt/diff/native verifier exit 0. Report `docs/research/GPU_VALIDATION_CAMPAIGN_G1_G4_2026-12-31/README.md`; tracker issue #63; forgeCORE handoff #34. No NemoChonk/DeepSeek/large-model/performance/fault-injection claim.

> **N6.0 session checkpoints, restore and context branching — CPU validation campaign (2026-12-31, PASSED; GPU/hardware deferred):** authorized CPU validation on final tree (`cb68a22` validation fix) passed: check exit 0; Clippy 0 errors/190 pre-existing warning lines; focused native_kv_state 9/0, execution_session 4/0, service_server 13/0, request_scheduler 10/0, dependency contract 3/0; workspace **1,424 passed / 0 failed / 161 ignored** across 48 suites; dense fixture bounded 3/session 8/prefix reuse 1/cancellation 1 + corrupt-import fail-closed 1/0; N6 JSON-lines **105/105** (create/list/restore/branch outputs matched fresh full-reset baselines with full prefix reuse; LRU/reject eviction/capacity/accounting, release, busy/cancel/complete cleanup, unsupported/incompatible/fail-closed); N5 regression **100/100**; N4.0/N4.1 regression **124/124**; native CPU verifier exit 0; `git diff --check` exit 0; no N6-added rustfmt diff (12/42 pre-existing sections remain in inference_service/lib). Report `docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/n6-0-validation-evidence/`. No GPU/CUDA/real-model/hardware validation claim.

> **N6.0 session checkpoints, restore and context branching (2026-12-31 — implementation published; original source-only pre-validation status):** RAMforge-only extension of N4.1 `ExecutionSession` + existing bounded `NativeKvStateCache`: optional `checkpoint_cache` policy (`NativeKvStateConfig`; requires `context_reuse=allow_prefix_reuse` and prefix-reuse-capable service/model) with separate host `SharedMemoryBudget`; explicit `session_checkpoint_create/list/restore/release` commands (section 3.7 of `docs/SERVICE_PROTOCOL.md`); exact resident token tracking from completed reusable requests; exact `NativeKvContextKey` compatibility; restore in `ready` or after fresh context reconstruction in `needs_context_reset`; restored token prefix installed as active reusable prefix for sequential branching; native import/clear fail-closed transitions; provider-owned CUDA paged-KV rejection; checkpoint cache shutdown + cleanup verification in unload/session close. Existing sessions without `checkpoint_cache` and N4/N5 behavior unchanged; checkpoints are process-local host RAM, not durable files or multi-context concurrency. **Validation NOT EXECUTED**: per mission restriction no compilation/build/tests/Clippy/benchmarks/model/GPU runs; only static rustfmt and `git diff --check`; added unit/protocol tests and future JSON-lines validation plan unexecuted. Report `docs/research/N6_0_SESSION_CHECKPOINTS_AND_CONTEXT_BRANCH_2026-12-31/README.md`; issue #62, Project #6 item `PVTI_lAHOBCifs84BwXpczhW6TRM` Status Review; contract `docs/SERVICE_PROTOCOL.md`.

> **FC-PAGED-KV compile recovery and N5.0 integration recovery (2026-12-31):** forgeCORE issue #25's five B2 mirror-integrity compile errors were corrected at public `ba4c740` with follow-up all-target test fixes at `954bbb6` and executed CPU validation evidence at `10ed781afb45f712b7628a8b024ed6c9d2a79a70` (forgeCORE workspace 576/0/90 across 61 test binaries; Clippy 0 errors). RAMforge adopted that exact public pin in `3c8a75c` (Cargo.toml/lock, revision contract, verifier comment; no local patch or native change). Real public-dependency integrated validation on the separated 16-patch CPU native tree passed: check/all-targets exit 0; Clippy 0 errors/190 warning lines; workspace **1,419/0/160**; dense-fixture bounded 3/session 8/prefix 1/cancel 1; N5.0 JSON-lines **100/100** and N4.0/N4.1 **124/124**; dependency contract 3/0; 16-patch CPU native verifier exit 0. N5.0 is unblocked; canonical old 14-patch native tree untouched and CUDA/GPU/hardware validation remains deferred. Report `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md`; external logs `fc25-recovery-evidence/`.

> **Engineering stabilization & harmonization (2026-12-19):** read-only baseline
> audit (`F-001..F-022`) and justified P0/P1 remediation on top of `1bb3cfe`
> covering supervisor/journal ownership and torn-tail integrity, host-staging
> error propagation and staged-pipeline cleanup, prefix-cache epoch
> invalidation, continuous release accounting, expert/CUDA dynamic cleanup,
> static/overwrite quiescence, paged-KV rollback and release ordering, and
> async streaming cancellation/pin/accounting paths. See
> [`docs/research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`](../research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/ENGINEERING_STABILIZATION_AUDIT.md)
> for the baseline, remediation report, async SSD→RAM→VRAM pipeline readiness
> verdict and cross-repository contract matrix. Notes below remain dated
> historical milestones; current dependency pin is forgeCORE
> `55166f98327187c45be245c7b734e90555ab2192`.

> **Async pipeline architecture design (2026-12-19, Checkpoint 1 — proposed
> only):** the coordinated `ASYNC-PIPELINE-ARCHITECTURE-DESIGN` campaign
> publishes RAMforge's proposed 12-stage architecture, lifecycle, boundary
> questions, provider compatibility decision, future phase plan and evidence at
> [`docs/research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/`](../research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/RAMFORGE_ARCHITECTURE.md).
> This is architecture/documentation only: no async pipeline, scheduler,
> prefetch engine, transfer job/queue, API/ABI, pin/native code or runtime
> behavior is implemented or authorized. forgeCORE's independent proposal,
> contract response and resolutions (`fe7bb2e`/`d5528eb`/`73d2610`) have been
> compared and the shared architecture/boundary convergence record is mutually
> acknowledged with Stage 0 conditions: RAMforge accepts provider directions
> with conditions, initial-pipeline exclusions (D2D job use and paged-KV/memory
> exclusions) are OUT OF SCOPE, and underlying populated-fork/generic-Memory
> conflicts remain open. Exact contract API/ABI/version/native implementation,
> tests and separate provider-adoption authorization remain prerequisites;
> implementation/pipeline/overlap/production remain NO-GO. Current dependency
> pin remains forgeCORE `55166f98327187c45be245c7b734e90555ab2192`, with
> provider-main `635cc40` fixes/native patch 0014 not adopted; no milestone
> below is advanced by this design record.

> **N0 NemoChonk target characterization (2026-12-20 — research/metadata
> only; primary MoE target ordering):** `N0-NEMOCHONK-TARGET-CHARACTERIZATION`
> completes metadata-only assessment of
> `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` and identifies
> **NemoChonk-Nano-95B-A7B as the primary upcoming MoE target**; the
> **Qwen3.8-177B target is retained as the subsequent target** (R10-C-08 was
> not removed or downgraded by N0). The artifact is `nemochonk`, 40 layers,
> 28 MoE layers, 512 experts/top-10 (+1 shared), 56 MXFP4 routed-expert
> tensors, 53,382,844,864 bytes; actual tensor mix is F32/Q8_0/MXFP4 despite
> the directory label. RAMforge generic inspect/plan work, but execution is
> explicitly unsupported (`execution_supported=false`,
> `forgecore_execution_supported=false`), the pinned native tree has no
> `nemochonk` architecture, MXFP4 byte accounting is wrong (18 vs native 17
> bytes/block), `moe catalog` fails on the expert axis, and KV tools disagree
> (head_dim 192 vs explicit 256; per-layer KV array ignored). **No model load,
> inference, implementation, code/API/ABI/pin/native change or manual
> validation occurred.** Follow-ups: **N1 RAMforge metadata/admission hardening
> is implemented and tested** in the follow-up campaign/code commit `5d93e4b`
> (`docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/`); **N2
> provider/native `nemochonk`/MXFP4/tokenizer/KV support and N3 first bounded
> real-inference smoke remain PROPOSED / NOT STARTED**; N3 is blocked by N2 +
> measured memory admission. NemoChonk remains non-executable on the current
> pin. Report:
> [`docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md`](../research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md);
> Hub tracking issue #17 / Project item `PVTI_lAHOBCifs84BwXpczhTNOhE`.
> Async readiness is unchanged (implementation/pipeline/overlap/production
> NO-GO).

> **N1 generalized metadata & admission hardening (2026-12-20 — implemented
> and tested RAMforge-only; no architecture-specific execution support):**
> code commits `5d93e4b` + `50fb8b0` harden generic
> format geometry/physical storage accounting (exact MXFP4 17-byte block
> geometry, storage consistency summary), MoE expert-axis/layout validation
> aligned to provider-confirmed native `ne[2]` (3D/4D trailing-singleton
> layouts accepted; non-`ne[2]`/non-contiguous/ambiguous rejected),
> structured per-layer KV + explicit K/V + SSM/indexer metadata, shared
> inspect/plan/memory/forecast KV accounting with native padding and explicit
> unknowns, and staged capability assessment (metadata recognition,
> architecture registration, generic planning, implemented/validated execution
> and model preflight distinguished). Validation: workspace **1,291 passed /
> 0 failed / 138 ignored** parallel and serial; synthetic fixture and
> metadata-only CLI regression checks pass; N0 NemoChonk regressions corrected
> (consistent storage, catalog succeeds with corrected bytes, KV honestly
> unknown, execution still unsupported). forgeCORE counterpart audit (`0f254cb6`,
> issue #8) confirmed the native MXFP4/expert-axis/KV/capability facts and no
> provider change required. No full-model load/inference, no
> forgeCORE/pin/native change; N2/N3 remain **NOT STARTED / NOT AUTHORIZED**;
> manual validation **NOT TESTED**. Report:
> [`docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md`](../research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md);
> Hub tracking issue #18 / shared item `PVTI_lAHOBCifs84BwXpczhTQmEs`.

> **N2 NemoChonk execution gap analysis & implementation design (2026-12-20 —
> investigation/design only; no implementation authorization):**
> `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` completes the RAMforge-owned
> execution-path trace and implementation design for the primary target.
> **N2 design readiness is complete; implementation authorization, executable
> capability and hardware validation remain separate and false/not granted.**
> Findings: pinned native has no `nemochonk` architecture (first hard load
> failure `unknown model architecture`) and rejects `tokenizer.ggml.pre=
> tekken-num3` (only `tekken` is recognized), so provider/native work is the
> primary blocker; several tensor families have no native mapping; per-layer
> hybrid KV/SSM/indexer zero semantics and state layout are unestablished;
> provider `DType`/`QuantFormat`/GGUF inspect and CUDA expert bridge exclude
> MXFP4 even though native CPU/CUDA MXFP4 kernels exist; corrected active
> working set is 5.945 GiB vs 15.39 GiB host RAM (~4.7–4.8 GiB observed
> available) and 4 GiB VRAM. Recommended route: provider/native `nemochonk` +
> tokenizer implementation, separately authorized verified pin/native-manifest
> adoption, then a bounded CPU-only canonical N3 smoke using file-backed mmap
> (`use_extra_bufts=false`, `mmap-no-prefetch`), tiny context, explicit token
> IDs/finite-logit determinism, measured admission and zero-residue cleanup;
> dynamic GPU expert streaming/async overlap is deferred to N4 and no callback
> bridge is attached. N3 must fail closed with typed capacity rejection if
> measured admission fails. **No model load, context creation, tokenizer
> execution, inference, code/API/ABI/pin/native change or manual validation
> occurred; manual validation NOT TESTED.** Report:
> [`docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md`](../research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md);
> RAMforge tracking issue #20 / shared item `PVTI_lAHOBCifs84BwXpczhTRQkQ`;
> open provider handoff issue #21 / item `PVTI_lAHOBCifs84BwXpczhTRVXk`.

> **N2-R bounded CPU execution foundations (2026-12-22 — RAMforge-only
> implementation/tests; no NemoChonk execution or native change):**
> `N2-R-BOUNDED-CPU-EXECUTION-FOUNDATIONS` implements reusable
> RAMforge-owned foundations while N2-I provider readiness (forgeCORE issue
> #10) is investigated separately. Added `bounded_cpu`: fail-closed policy
> and admission separating file-backed model mapping bytes from anonymous
> host requirements (KV, computed/runtime estimates, policy safety headroom,
> OS `MemAvailable`, cgroup limit/current headroom; unknown KV/non-KV state
> rejected, never zeroed); `RuntimePlan::resolve_bounded_cpu` enforcing
> CPU-only, `mmap-no-prefetch`, no repack, one sequence and explicit load-mode
> validation; `InferenceService::with_bounded_cpu` pre-load admission before
> tokenizer/native work, post-load native tensor-storage host/file-backed
> verification, pre-context re-admission, post-context measured context+compute
> check, typed `ServiceError::BoundedCpuAdmissionRejected`, cleanup/unload
> semantics; explicit token-ID `generate_from_tokens`/`TokenGenerationOptions`
> and JSON-lines `prompt_tokens`; and CLI `serve --bounded-cpu`. Validation:
> workspace **1,303 passed / 0 failed / 138 ignored** across 44 targets;
> 12 new tests (6 unit, 4 synthetic-fixture integration, 2 service/protocol);
> no real-model load/inference, no tokenizer parity, no NemoChonk compatibility
> or hardware claim; manual validation **NOT TESTED**. Provider dependencies
> (pin advancement/rebase, native KV/SSM/indexer facts, measured memory
> breakdown, tokenizer validation) remain external N2-I/future N3 gates. See
> `docs/research/N2R_BOUNDED_CPU_EXECUTION_FOUNDATIONS_2026-12-22/README.md`;
> RAMforge tracking issue #22 / shared item `PVTI_lAHOBCifs84BwXpczhT3ERg`.

> **N2-I provider readiness convergence (2026-12-22 — RAMforge docs/coordination
> only; provider-contract readiness GO, NemoChonk N3 NO-GO now):**
> `N2-I-PROVIDER-READINESS` convergence reconciled forgeCORE's published N2-I
> provider evidence (`forgeCORE` public `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce`,
> evidence `3c9ce1b15d8a58318378d931ef436950f3ca3c60`, code/contract baseline
> `635cc40de1f7661694439f9933b3e6122aa7c35c`; 14 patches/29 files, not adopted)
> with RAMforge N1/N2/N2-R and Project #6. **Result:** provider contracts at
> RAMforge's unchanged pin `55166f98327187c45be245c7b734e90555ab2192` already
> satisfy the N2-R bounded CPU path (P0 provider deliverables none; no provider
> change requested/authorized); tiny-fixture probe confirms all tensors
> host+file-backed (12/12 and 37/37) and effective context padding 64→256, with
> host context+compute 8,192+53,056 B / 32,768+58,304 B (not NemoChonk evidence).
> **Confirmed RAMforge-owned N2-R consumer gaps (mandatory pre-N3):** effective
> padded `n_ctx`/`n_ctx_seq`/`n_seq_max` is not checked against
> `BoundedCpuPolicy` or re-admitted with effective context tokens (N2-R only
> rejects zero effective context and measures post-context memory); finite-logit
> validation is absent despite forgeCORE leaving NaN/Inf logits to the consumer
> (`sampling.rs`/continuous generation). N2-R targeted bounded-CPU tests
> re-verified **12 passed / 0 failed**; no RAMforge runtime code changed in
> N2-I convergence. **Decision: NO-GO for starting NemoChonk bounded CPU N3 at
> this baseline** — native pin still lacks `nemochonk`/`tekken-num3` (0 source
> matches in pinned native check); KV/SSM/indexer state bytes unknown and N2-R
> correctly rejects `RequiredResourcesUnknown`; mandatory gates are native pin
> advancement + 14-patch rebase/adoption/ABI/build/regression, post-adoption
> target residency/memory/cleanup measurements, authoritative state facts,
> `tekken-num3` validation, the two RAMforge consumer fixes, and explicit N3
> authorization. Optional/deferred: provider P2 docs/tests/typed host marker,
> optional pin bump to `635cc40`, MXFP4 safe dtype/callback changes (not required
> canonical N3), GPU streaming/async N4, 177B subsequent. **No provider/native/
> pin/model/hardware validation occurred; N3 remains not started/not authorized;
> manual validation NOT TESTED.** Report:
> `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`;
> RAMforge issue #23 / item `PVTI_lAHOBCifs84BwXpczhT4BE0`, shared item
> `PVTI_lAHOBCifs84BwXpczhT4BGc`; forgeCORE #10 Done; N2 handoff #21 resolved.

> **M5 bounded CPU runtime safety closure (2026-12-22 — RAMforge implementation
> and tests; X1/X2 resolved; N3 still NO-GO):**
> `M5-BOUNDED-CPU-RUNTIME-SAFETY-CLOSURE` closes both RAMforge-owned N2-I safety
> gaps at code commit `56af2c6d3fa6b5de06a4a407d327802f030afc59`. **X1:** new
> `BoundedCpuEffectiveConfiguration` / `validate_bounded_cpu_effective_configuration`
> / `effective_bounded_cpu_requirements` enforce native effective
> `n_ctx`/`n_ctx_seq`/`n_seq_max`/`n_batch`/`n_ubatch` against `BoundedCpuPolicy`;
> `InferenceService::create_session` rejects padding/sequence-policy bypass
> (`ContextLimitExceeded`, `MultipleSequencesNotAllowed`, `InvalidPlan`),
> re-admits effective resource requirements against fresh machine observations,
> rejects with typed `BoundedCpuAdmissionRejected` and unloads all runtime
> ownership while retaining policy, and records effective values in residency
> diagnostics on acceptance. **X2:** shared `sampling::validate_finite_logits`
> rejects NaN/+Inf/-Inf before sampling; `Sampler::sample_checked*`, direct
> token/text generation, batched, CUDA paged-KV, continuous, legacy and
> speculative argmax/verification reject non-finite logits fail-closed without
> synthetic token substitution while preserving valid finite behavior. **Tests:**
> 11 new tests; workspace **1,314 passed / 0 failed / 138 ignored** across 44
> targets in parallel and serial runs; `cargo check`/`clippy` exit 0 (pre-existing
> warning classes; no `-D warnings` claim); `git diff --check` clean. **No real
> model context, NemoChonk load/artifact access, inference or hardware validation;
> provider pin `55166f9`/native `v0.5.0` + 13/29 unchanged; no forgeCORE task
> created; manual validation NOT TESTED.** N3 remains **NO-GO** (M1–M4/M6 open/
> unauthorized). Report:
> `docs/research/M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/README.md`;
> RAMforge issue #24 / item `PVTI_lAHOBCifs84BwXpczhT4fdY`, shared item
> `PVTI_lAHOBCifs84BwXpczhT4fgo`.

> **M1–M4 NemoChonk native readiness phase baseline (2026-12-22 — Hub
> coordination / RAMforge readiness assessment; N3 NO-GO):**
> phase `M1-M4-NEMOCHONK-NATIVE-READINESS` opened through Project #6; RAMforge
> readiness report
> `docs/research/M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`;
> RAMforge issue #25 / item `PVTI_lAHOBCifs84BwXpczhT5-MU`; shared phase
> `PVTI_lAHOBCifs84BwXpczhT5-Ps`, outcomes M1 `PVTI_lAHOBCifs84BwXpczhT5-S4`
> (In Progress), M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` (Blocked), M3
> `PVTI_lAHOBCifs84BwXpczhT5-Yk` (Blocked), M4 `PVTI_lAHOBCifs84BwXpczhT5-bU`
> (Blocked). Baselines: RAMforge `79220f0`; forgeCORE public `1e6b48c`
> (N2.1 design docs-only; code baseline `635cc40`; native 14 patches/29 files at
> `v0.5.0`); RAMforge pin unchanged `55166f9` / native 13/29. **Status:**
> **M1** design-only — proposed target `517de4be6`/`b13531`; all 14 patches need
> semantic re-authoring; no target build/migration; provider N2.2 issue #12 open
> with no implementation evidence at baseline check; **M2** RAMforge bounded CPU
> policy/M5 synthetic tests ready (1,314 passed/0 failed/138 ignored), but target
> NemoChonk load/residency/effective-config/memory/cleanup guarantees absent
> (tiny-fixture and source evidence only); **M3** authoritative attention/KV/
> SSM/indexer state-byte facts absent/unknown (`state_size` serialization-only;
> aggregate memory breakdown; `RequiredResourcesUnknown` correct); **M4**
> `tekken-num3` source-present at target only; current pinned native rejects it;
> no target load/encode/decode/parity; explicit-token smoke boundary documented
> without parity claim. **Decision: NO-GO for NemoChonk bounded CPU N3 at this
> baseline**; provider/upstream ownership and remaining dependencies clear; no
> RAMforge pin/native/provider change, model access/load, inference or hardware
> validation; **manual validation NOT TESTED**. Report:
> `docs/research/M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`.

> **M1 follow-up — N2.2 provider migration tracking (2026-12-22 — RAMforge
> consumer tracking snapshot; M1 still open, N3 NO-GO):** live public check
> confirms forgeCORE N2.2 issue #12 remains OPEN (`2026-12-22T14:26:56Z`,
> 0 comments; Project item `PVTI_lAHOBCifs84BwXpczhT57vg` In Progress,
> provider-owned; no public implementation/evidence commits), forgeCORE public
> `main` still `1e6b48c` docs-only, RAMforge pin unchanged `55166f9` / native
> `v0.5.0` + 13/29. RAMforge tracking report
> `docs/research/M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/README.md`; issue #26 /
> item `PVTI_lAHOBCifs84BwXpczhT67E8` (tracking snapshot Done; final comment in
> Hub); shared phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1
> `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `...T5-WE`, M3 `...T5-Yk`,
> M4 `...T5-bU` Blocked. **No N2.2 target baseline/patch migration/ABI/
> forge-sys/build/regression/provider-contract evidence is publicly available;
> M1 remains open/In Progress and cannot be accepted from design/source
> presence or in-progress work. M2–M4 remain Blocked; N3 remains NO-GO/not
> authorized.** Consumer contract compatibility checklist/risks (bounded CPU
> provider APIs, target n_ctx padding/M5 effective policy, live residency,
> explicit decode/batch wrapper, memory/state facts, lifecycle/cleanup, ABI raw
> layout, tokenizer/M4) recorded in the follow-up report; no pin/runtime/native/
> model/hardware change; manual validation NOT TESTED.

> **M1 N2.2 provider delivery watch & consumer reassessment (2026-12-22 — RAMforge
> consumer review; provider baseline accepted at source/API level; M1 still open,
> N3 NO-GO):** forgeCORE published N2.2 at public `38ee3ed907a5759ebffd2df887df0c39eaf4b315`
> (implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`; issue #12 closed/Done
> `15:27:34Z`; target `517de4be6`/`b13531`; manifest SHA `1abc783...`; 14 patches
> / 30 files verified by hash/apply/replay). Reviewed evidence: forge-sys layout
> 13/13, clean CPU builds, workspace CPU **544 passed / 0 failed / 78 ignored**
> (69 binaries), CUDA 13.5.37 build + RTX 3050 fixture/contract hardware **44/44**
> (Qwen2.5 model-env skipped), public `forge-core` API/contracts unchanged per
> provider docs, independent public-source comparison confirms `model.rs`/
> `batch.rs`/`residency.rs`/`memory.rs` identical to pinned `55166f9` and bounded
> `context.rs` APIs/`ContextOptions` preserved. **No confirmed public API/contract
> mismatch affecting RAMforge bounded CPU path at source/API level; provider
> baseline accepted at source-contract level. Separately scoped RAMforge
> pin-adoption/native rebuild/relink/verifier/dependency-contract-tests/workspace
> verification is still required** before M1 closure/adoption; **M1 remains In
> Progress/open**, **M2–M4 Blocked**, **M5 complete**, **M6/N3 NO-GO**. No
> NemoChonk/real model artifact load/context/tokenizer/inference, target-model
> validation or hardware model validation occurred; RAMforge pin `55166f9`/native
> `v0.5.0` + 13/29 unchanged; manual validation NOT TESTED. Report:
> `docs/research/M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md`; issue #27 /
> item `PVTI_lAHOBCifs84BwXpczhT8PCo`; shared phase/M1 items updated.

> **M1 b13531 candidate consumer validation review (2026-12-22 — isolated
> RAMforge validation; recommendation GO WITH PREREQUISITES; production pin
> unchanged; M1 still open, N3 NO-GO):** isolated validation under
> `/var/tmp/m1-consumer-review` of forgeCORE `38ee3ed` / target
> `517de4be6`/`b13531` (manifest `1abc783...`, 14 patches/30 files): manifest
> `hash-check`/`verify-applied`/`verify-series`/`verify-native-pin` exit 0;
> independent clean CPU and CUDA target native builds; isolated RAMforge clone
> pin-only compile exit 0 and tests **1,313 passed / 1 failed / 138 ignored**
> (sole failure hardcoded `EXPECTED_FORGECORE_REV`); bounded 7-file isolated
> metadata/verifier/test-helper migration (`Cargo.toml`, `Cargo.lock`,
> `EXPECTED_FORGECORE_REV`, `gpu_runtime.rs`, `residency.rs`,
> `verify-native-r124.sh`, `test.sh`) yields **1,314 passed / 0 failed / 138
> ignored** on CPU and CUDA-linked builds; migrated verifier passes CPU and
> full independent CUDA; plain Clippy exit 0, strict `-D warnings` hits 114
> pre-existing lints (not candidate-specific). Classification: source/API
> **Compatible**, compile/link **Compatible**, non-model workspace tests
> **Requires Migration** (metadata/constants/verifier only; no behavioral
> failure), hardware/real-model/NemoChonk/tokenizer/state
> **Untested/Inconclusive**. **Recommendation: GO WITH PREREQUISITES** for a
> separately authorized RAMforge production adoption commit (apply bounded
> migration + current-reference docs, clean CPU/CUDA rebuild/relink, record
> canonical CUDA artifact digest, rerun check/tests/verifier). No provider
> clarification/correction required and no provider handoff created.
> Production RAMforge pin `55166f9`/native `v0.5.0`+13/29 unchanged; **M1
> remains In Progress/open** until explicit adoption; **M2–M4 Blocked**,
> **M5 complete**, **M6/N3 NO-GO**. Report:
> `docs/research/M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md`; issue #28 /
> item `PVTI_lAHOBCifs84BwXpczhT8vxw`; shared phase/M1 items updated; manual
> validation NOT TESTED.

> **M1 N2.3 provider successor consumer review (2026-12-22 — incremental
> isolated RAMforge validation; recommendation GO WITH PREREQUISITES;
> production pin unchanged; M1 still open, N3 NO-GO):** reviewed authoritative
> N2.3 successor at forgeCORE public `8fe14e3` / implementation `9d11a9e`
> (fast-forward `38ee3ed..9d11a9e..8fe14e3`; target `517de4be6`/`b13531`
> unchanged; manifest `65a4b14b...`; 14 patches/30 files; issue #13
> closed/Done). N2.2→N2.3 diff is internal provider code/tests/patch-series:
> patch 0006 fixes the paged multi-stream batch splitter (`split_simple` only
> for `n_stream == 1`; multi-stream paged uses target `split_equal`, fixing
> FC-N23-01 native abort on mixed multi-sequence batches); patches
> 0007/0008/0011 only update blob index lines; internal Rust helpers add exact
> `deepseek41` DSV4-memory detection and `hy_v4_flash` effective unified-KV
> caching (FC-N23-02/03) with no public API/C ABI/contract change. RAMforge
> consumer trace: dedicated CUDA paged path uses single-sequence batches and
> remains compatible; generic multi-sequence batch helpers benefit from the
> fix if used on a paged context; no runtime adaptation required. `deepseek41`
> and `hy_v4_flash` remain unregistered/fail-closed at RAMforge execution
> registry/preflight/paged-KV layers; RAMforge already treats `deepseek4*` as
> MLA-like conservative estimates and records indexer/SSM non-KV state as
> unknown; no architecture-specific execution support is claimed, and both
> remain runtime-untested at provider/consumer level. N2.2 seven-file
> migration must be adjusted for N2.3 revision (`8fe14e3`), new
> `llama-kv-cache.cpp` hash `19d87fce...`, manifest `65a4b14b...`, and new
> canonical CUDA digest; N2.2-migrated verifier correctly fails on the N2.3
> source hash. Isolated validation: manifest apply/replay/verify exit 0;
> independent clean CPU/CUDA builds; pre-migration check exit 0/tests
> **1,313/1/138** (sole failure `EXPECTED_FORGECORE_REV`); N2.3-adjusted
> migration yields **1,314 passed / 0 failed / 138 ignored** CPU and
> CUDA-linked, migrated verifier CPU/full CUDA exit 0, focused tests pass,
> provider pure context 9/9 and forge-sys 13/13 against independent build;
> plain Clippy exit 0 (pre-existing warnings only). Classification: source/API
> **Compatible**, compile/link **Compatible**, non-model tests **Requires
> Migration** (metadata/constants/verifier only), hardware/real-model/
> NemoChonk/tokenizer/state **Untested/Inconclusive**. **Recommendation: GO
> WITH PREREQUISITES** for separate authorized production adoption; no
> provider clarification/correction required and no provider handoff created.
> Production RAMforge pin `55166f9`/native `v0.5.0`+13/29 unchanged; **M1
> In Progress/open** until explicit adoption; **M2–M4 Blocked**, **M5
> complete**, **M6/N3 NO-GO**. Report:
> `docs/research/M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md`; issue #29 /
> item `PVTI_lAHOBCifs84BwXpczhUEXiw`; shared phase/M1 items updated; manual
> validation NOT TESTED.

> **M1 N2.3 production pin adoption & native integration (2026-12-22/23 —
> explicitly authorized RAMforge adoption; M1 production adoption complete
> and closed; NemoChonk readiness ~34%; M2–M4 Blocked; N3 NO-GO):** forgeCORE production pin adopted from
> `55166f98...` / native `v0.5.0` `7fe450e1...` + 13/29 to
> `8fe14e3df04bad9f980c8dba09a14942056d211e` / native `b13531`
> `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + N2.3 manifest
> `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`
> (14 patches / 30 files; applied `src/llama-kv-cache.cpp` hash
> `19d87fce...`). Bounded 7-file migration + current-reference docs:
> pin/lock, `EXPECTED_FORGECORE_REV`, `gpu_runtime.rs` constants (canonical
> CUDA digest `a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a`), `residency.rs` native pin,
> `verify-native-r124.sh`, `test.sh` (`FORGE_LLAMA_BUILD_DIR`). Fresh canonical
> workspace native tree built cleanly from exact target + manifest;
> independent CPU/CUDA builds, ABI/symbol verification, migrated verifier,
> full non-model workspace CPU/CUDA-linked tests **1,314 passed / 0 failed /
> 138 ignored**; NemoChonk readiness assessment **~34%** (range 28–40%;
> generic/foundation ~87%, target-specific ~17%, end-to-end load/inference 0%;
> end-to-end execution gates blocked); M1 production adoption complete and
> closed; no runtime logic/public API change; no real-model/NemoChonk/
> tokenizer/inference/manual/hardware-model validation. Report:
> `docs/research/M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md`; issue #30 / item
> `PVTI_lAHOBCifs84BwXpczhUEpmE`; existing M1 item/parent phase updated; M2–M4
> remain Blocked pending their own evidence/authorization; N3 remains NO-GO.

> **M2-A NemoChonk bounded CPU load & residency validation (2026-12-23 — target-specific investigation; M2/M3/M4 Blocked; N3 NO-GO):** actual read-only `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` artifact inspected (2 shards, 53,382,844,864 bytes; shard SHA-256 `acaa1922...` / `c874ab8b...`; `nemochonk`, 1,048 tensors, 56 MXFP4 tensors, 40 layers, 512 experts top-10, `tekken-num3` metadata; exact KV array with 32 zero entries; SSM/indexer metadata). Machine before attempt: 15.39 GiB host RAM, ~6.4 GiB available, ~6.85 GB machine-profile host available, cgroup limit unavailable, 12 logical CPUs; no GPU used. Bounded CPU policy defaults (256 MiB headroom, 80% max utilization, max 4,096 context, max 1 sequence); bounded request context 64/batch 1/ubatch 1/threads 2/f16/f16, CPU-only mmap-no-prefetch/no-repack enforced. `ramforge serve --bounded-cpu ...` exited **1** in **0.843 s** (max RSS 315,756 KiB) with **`required_resources_unknown`** before tokenizer/native model load: KV accounting refused due 32 zero per-layer entries and SSM/indexer non-KV state bytes unestablished; generic `plan` preflight also reports `nemochonk` unsupported execution architecture. Native target source/compiled `llama_model_nemochonk` symbols present (source/compiled evidence only; target load not reached). No model load/context/tensor residency/effective context/tokenizer/inference/CUDA; process exited cleanly with no leftover/residue and artifact unchanged. **M2 remains Blocked** pending M3 authoritative hybrid-state accounting (recommended next step: M3-A state-fact derivation/measurement, separate authorization), M3/M4 remain Blocked, N3 NO-GO; readiness remains ~34%; manual validation/NemoChonk execution NOT TESTED. Report: `docs/research/M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md`; issue #31 / item `PVTI_lAHOBCifs84BwXpczhUFl8g`; existing M2/M3/phase items updated; no duplicate campaign/provider issue.

> **M3-A NemoChonk hybrid state semantics & memory accounting (2026-12-23 — source-derived state facts + RAMforge implementation/tests; M3 source-fact/accounting outcome complete, M2 Blocked pending separate M2-A retry, M4 independent/Blocked, N3 NO-GO):** adopted b13531 native source traced (`models/nemochonk.cpp`, `llama-model.cpp`, `llama-memory-hybrid-idx.cpp`, `llama-memory-recurrent.cpp`, `llama-kv-cache.cpp`): 32 zero per-layer `attention.head_count_kv` entries are recurrent SSM layers (`is_recr_impl[i] = n_head_kv(i)==0`); 8 positive layers `[3,7,12,17,22,27,32,36]` own 1-KV-head attention KV plus K-only indexer side cache; 32 recurrent layers own F32 conv state (50,688 elements) + recurrent state (393,216 elements) per sequence cell; provider path `n_rs_seq=0`, default trunk only, no MTP/sliding-window/kpool/paged-KV. RAMforge adds a strictly validated `nemochonk-hybrid-v1` layout (`HybridStateLayout`) with source formulas, 256-token/32-byte padding and quantized rotation buffers; `ModelRequirements.state_breakdown` (optional/additive) exposes attention KV, indexer cache and recurrent state; bounded CPU admission maps them to `kv-cache`, `indexer-cache`, `non-kv-state:ssm` HostAnonymous Estimated components and preserves `RequiredResourcesUnknown` for unsupported/unvalidated variants/architectures. Actual target **metadata-only** probes (`machine --json --export --context 64 ...`, `kv inspect --context 64 --json`; no model/context/tokenizer/native load) report **59,441,152 B** total state at effective 256 cells F16: attention KV `2,097,152` + indexer `524,288` + recurrent/SSM `56,819,712`; `unknown_requirements=[]`, `certainty=estimated`; F32/F32 62,062,592 B; Q8_0/Q8_0 60,964,864 B including rotation buffers; 4,096 context 98,762,752 B. Workspace **1,319 passed / 0 failed / 138 ignored** (5 new focused tests); scoped Clippy exit 0 (pre-existing warnings only); artifact sizes/mtimes/SHA-256 unchanged; no NemoChonk model load/context/tokenizer/inference/CUDA; no provider/native change or new provider issue requested (existing N2.3 aggregate `memory_breakdown` suffices to validate predicted state bytes post-context). **M2 remains Blocked** pending separately authorized M2-A retry to validate predicted state bytes/effective config/cleanup against native facts; **M3 shared outcome Done** for authoritative source-derived state facts accepted by RAMforge policy; **M4 remains independent/Blocked**; **N3 remains NO-GO/not authorized**. Readiness updated to **~39%** (range ~32–45%, medium-low confidence; not execution probability; end-to-end load/inference 0%); manual validation/NemoChonk execution NOT TESTED. Report: `docs/research/M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md`.

> **M3-B NemoChonk native bring-up & readiness convergence (2026-12-23 — bounded CPU native load/context validated; M2/M4 readiness resolved; N3 NO-GO):** on the adopted N2.3 production baseline (`8fe14e3` / `b13531` + manifest `65a4b14b`, 14/30) and unchanged bounded CPU policy, actual read-only target probes (requested context 64/batch 1/ubatch 1/seq 1/threads 2, CPU-only, GPU layers 0, `mmap-no-prefetch`, no repack; F16 then F32) passed admission (`outcome=admitted`, empty unknowns), loaded the native CPU model (**`nemochonk ?B MXFP4 MoE`**, 95,192,439,439 params, 40 CPU layers / 0 GPU layers, output cpu, repack disabled) and created a ready native context with effective **`n_ctx=256`, `n_ctx_seq=256`, `n_batch=1`, `n_ubatch=1`, `n_seq_max=1`, threads 2**. All **1,048/1,048 tensors were host+file-backed** (`53,363,567,164 B`: 598 F32 + 56 MXFP4 + 394 Q8_0; zero non-host/non-file-backed); corrected two-shard mapping diagnostics aggregate `53,363,580,928 B` mapped with zero resident model RSS (no prefetch/no execution). Native `Context::memory_breakdown` context bytes were **59,441,152 B** (F16) and **62,062,592 B** (F32), matching M3-A predictions exactly (attention KV 2,097,152/4,194,304 + indexer 524,288/1,048,576 + recurrent/SSM 56,819,712), with native compute `2,095,840 B` and post-context residency `within=true` (admitted anonymous 864,755,712/867,377,152 B; process peak RSS ~704.6–705.3 MB). Provider-native `tekken-num3` tokenizer was independently validated on the actual target (`Bpe`, vocab 262,144, BOS/EOS/PAD/NL ids; ASCII/whitespace/digits/accents/CJK/emoji/specials/trailing-space encode+decode correct; out-of-range typed error); the pure-Rust RAMforge tokenizer is **not** `tekken-num3`-correct, so RAMforge service prompt/streaming-decode paths were routed to the provider-native tokenizer (explicit-token path unchanged) and multi-shard smaps residency diagnostics were fixed. Service unload returned `terminated`, cleared model/context IDs, and removed both mappings; in-process RSS remained ~570.9 MB in the probe harness (process exit clean; in-process zero-residue partially validated). Workspace **1,322 passed / 0 failed / 138 ignored**; focused tests + tiny-fixture native tokenizer/streaming test passed; scoped Clippy warnings pre-existing only; artifact sizes/mtimes/SHA-256 unchanged; no forgeCORE/native/provider change; **no inference, decode, generation, tokenization-to-model, CUDA or N3 occurred**. M1 Done; M2/M3/M4 readiness items Done at bounded scope (M2 load/residency/effective-config/accounting/service-cleanup; M4 provider tokenizer validation + service integration); M1–M4 phase Done; **N3 remains NO-GO/not authorized** (execution registration/preflight and explicit N3 authorization remain prerequisites). Readiness updated to **~66%** (range **~58–73%**, medium confidence; not execution probability; end-to-end inference 0%). Report: `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/README.md`; issue #33. Manual validation/NemoChonk inference NOT TESTED.

> **N4 NemoChonk execution readiness & runtime contract convergence (2026-12-23 — stages/gates/tokenizer/lifecycle/contract; no inference; N3 NO-GO):** RAMforge-only convergence on the M3-B baseline (`89cca1f`; provider pin `8fe14e3` / native `b13531` + manifest `65a4b14b` unchanged; public forgeCORE main `a0a826a` observed, not adopted). Staged capability registry now explicitly registers `nemochonk` with separate metadata-validation/model-load/context-construction/provider-native-tokenizer stages **Supported** and legacy/forgeCORE **inference execution NotYet**; per-model strict hybrid metadata validation fails closed for unsupported variants; `CapabilityStages` is additive in assessment JSON and printed by `support`/`inspect`/`plan`; target `inspect --json` reports recognition/metadata/load/context/tokenizer true and inference false. Service capabilities report `inference_execution_supported=false` for NemoChonk with explicit reason/tokenizer contract and disable streaming/cancellation claims; all service inference/decode/generation/logit-probe paths, benchmark runner and CLI inference/calibration/schedule/monitor/optimization commands fail closed before decode; `streaming_overlap` legacy path gated before pure tokenization. New `TokenizerContract`/`ProviderStreamingDecoder` module is the authoritative loaded-model provider-native `tekken-num3` implementation; service and forgecore CLI inference/speculative/calibration/native-KV-benchmark paths migrated; complete call-site inventory recorded; pure-Rust tokenizer retained only for legacy `llama`/`qwen2`/TUI/fixture paths and gated pre-load scheduler commands where NemoChonk is rejected before tokenization. New `ServiceUnloadReport` + `unload_with_report()` separates service ownership clearing, native destruction, mapping removal, allocator retention and process-exit release; bounded 3-cycle actual-target probe (F16 context 64, no decode) passed: context bytes 59,441,152 / compute 2,095,840 exact each cycle, 1,048/1,048 tensors host+file-backed, mappings 2→0 (53,363,580,928→0) each cycle, state terminated/no errors, after-unload RSS 431,632,384→508,907,520→509,833,216 B plateau (one-time allocator/heap retention, attribution partial; process exited 0; no guard breach), provider tokenizer 11-case streaming==non-streaming and service==provider checks pass, special/out-of-range errors typed. `BoundedCpuServiceContract` makes CPU-only/no-prefetch/no-repack/single-seq/policy/KV/flash/tokenizer/input-mode/cancellation/stop conditions and unmeasured decode-resource facts explicit; admission allowance 864,755,712 B vs observed process peak 566,661,120 B; decode-time delta remains unmeasured and N3 must observe it. Separate `N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md` defines mandatory/optional criteria, stop conditions, minimal two-decode experiment, determinism expectations and success limits. Workspace **1,327 passed / 0 failed / 140 ignored**; Clippy pre-existing warnings only; artifact sizes/mtimes/SHA-256 unchanged; no inference/decode/logits/sampling/generation/CUDA/N3; no forgeCORE/native change or provider issue. **N3 remains NO-GO / explicitly unauthorized**; readiness ~78% (range ~70–84%, medium confidence; not execution probability; end-to-end inference 0%). Reports: `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/README.md` and `N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md`. Manual validation/NemoChonk inference NOT TESTED.

> **N3 NemoChonk first bounded CPU inference & runtime validation (2026-12-23 — explicitly authorized target-scoped N3 path; bounded decode validated, generic inference still fail-closed):** on current main baseline `554df8d` (N4 `05d88bc` advanced by committed FC-ASYNC-02 adoption) with provider pin `692d6003f1ef6461106a968399090fa7bff758fb` / native `b13531` `517de4be...` + manifest `c6a3ac77...` (14/30; verifier exit 0 before/after), RAMforge adds an explicit target-scoped N3 activation path (`n3_experiment` module, `InferenceService::authorize_n3_bounded_cpu_experiment`, mode/budget-aware generation gate, per-decode logit/memory observations, `GenerationReport`/status authorization fields, explicit CLI `n3-experiment --confirm-bounded-cpu-n3`); generic `nemochonk` inference remains fail-closed/`NotYet`. Official bounded CPU experiments (context 64→effective 256, batch/ubatch 1, seq 1, threads 2, F16/F16, CPU-only, `mmap-no-prefetch`, no repack, greedy, max 2 tokens/run, max 8 prompt tokens, repeat in fresh context) passed: **Path A explicit tokens `[1]`** decoded prompt pos 0 (262,144 finite logits, argmax 1035, checksum `0aee204261c32001`) and continuation pos 1 (argmax 1032, checksum `727a966d939b6807`), generating `[1035,1032]` (`"# "`) identically in two fresh contexts; **Path B text prompt/streaming `café naïve — résumé`** provider-native `tekken-num3` encoded `[1,2352,61989,191875,1651,3206,108958]` (7 tokens, matches N4 matrix), decoded prompt pos 0 (argmax 1266, checksum `c0ae924624af0471`) and continuation pos 7 (argmax 1035, checksum `99de11b3d0595f2d`), generating `[1266,1035]` (`"\n\n#"`), streaming pieces `["\n\n","#"]` equal report text and non-streaming provider decode, repeats identical token IDs/checksums. Both admitted (`unknowns=[]`, anonymous required `864,749,568/864,755,712 B`, headroom `256 MiB`), 1,048/1,048 tensors host+file-backed (`53,363,567,164 B`), native context `59,441,152 B`/compute `2,095,840 B` within admission; anonymous peak `680,787,968 B` (<90% guard `778,280,140 B`), file-backed mapped weight residency tracked separately (~5–6.3 GB during faults; mappings 2→0 at unload), min host available >6.9 GB, timeout/guards no breach. Unload reports `terminated`, model/session/tokenizer absent, IDs cleared, mappings `53,363,580,928→0`, errors empty, no leftover process; artifact SHA-256/sizes/mtimes unchanged. Defects fixed: pre-cancelled generation now returns `Cancelled` before prompt decode/KV mutation (fixture regression test), N3 run success requires exact generated-token/observation/finite-logit completion; pre-official mixed-baseline runs excluded after concurrent native swap. Workspace **1,334 passed / 0 failed / 142 ignored** (47 suites); Clippy exit 0 pre-existing warning classes only; `git diff --check` clean; no provider/native/pin/artifact edit by N3; no CUDA/long-context/quality/throughput/production claim. Generic `nemochonk` inference stays `NotYet`; promotion is a separate decision. Report: `docs/research/N3_NEMOCHONK_FIRST_BOUNDED_INFERENCE_AND_RUNTIME_VALIDATION_2026-12-23/README.md`.
> **FC-ASYNC-02 async expert-transfer consumer integration & validation (2026-12-23 — provider candidate published, RAMforge consumer adapter + native candidate rebuild + RTX 3050 validation; pipeline/overlap NO-GO):** forgeCORE provider branch `campaign/fc-async-01-expert-transfer` published at **`692d6003f1ef6461106a968399090fa7bff758fb`** (provider implementation `6b03049...`; FC-ASYNC-02 evidence `692d600...`; includes prior FC-N14 `87c1a6f`/`2ce951d` registration ordering/FFI guard fixes and FC-N15 `298539d`/`b49fbaa` lifecycle hardening; native manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`, 14/30, upstream pin unchanged `b13531` `517de4be...`). Provider assurance fixed F-ASYNC-02-F01..F07 (Unix-wall-clock timestamps, pre-submit shutdown guard, non-wrapping job-id allocation, coherent locked stats/history/unresolved updates, live-view/publication exclusions, synthetic completed safety observation, stale design/readiness docs) without changing existing public API/layouts/contract versions; provider CPU/CUDA/RTX evidence at `docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/`. RAMforge pins the exact candidate commit in `Cargo.toml`/`Cargo.lock`/`EXPECTED_FORGECORE_REV`/`R12_4_FORGECORE_REV` (no path/patch override), updates `scripts/verify-native-r124.sh` for the candidate manifest/applied hashes/patch 0014/CUDA digest, and builds a fresh clean candidate native tree `/var/tmp/forge-async02-native` (CPU `build`, CUDA `build-cuda`; measured CUDA `libggml-cuda.so.1.3.0` SHA-256 `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`; installed to canonical sibling `/home/neon/Documents/CODE LOCAL/forge/native`; old N2.3 tree preserved at `/var/tmp/ramforge-native-n23-backup-2026-12-23`, never mixed). RAMforge `CudaExternalExpertManager` adds a narrow additive schema-1 async H2D consumer over forgeCORE `GpuExpertTransferJob`: bounded pending/staging admission, separate `DeviceMemoryBudget` charge, policy job/resource ids, pinned staging/device owner lifetime, completion polling/registration, provider identity/completion-time accounting snapshot mirror, cancel-unsupported report, history/eviction counters, fail-closed retention, cleanup refusal while unresolved and explicit quiescent-boundary bind after completion (no automatic publication). RAMforge code commit `576991f16bd044b448ad41fb18c0982ab71cb7fc` (validation on clean clone `05d88bc` + FC-ASYNC-02 changes): CPU and CUDA-linked non-model workspace tests **1327 passed / 0 failed / 142 ignored** each; RTX 3050 `tiny-qwen2moe` F32 `cuda_external_experts_real` 4 passed / 0 failed including async upload lifecycle/parity (`max |Δlogit| = 0.0`) and pending-limit/staging-limit/device-budget rejection/cleanup tests plus existing sync workload/validation tests; native verifier/check/Clippy/fmt/docs checks passed; no model inference beyond the F32 fixture parity workload, no NemoChonk/N3 change, no quantized async expert, no in-flight cancellation, no device-loss recovery, no scheduler/prefetch/overlap/performance claim; **pipeline/overlap/production NO-GO; manual validation NOT TESTED.** Report: `docs/research/FC_ASYNC_02_CONSUMER_INTEGRATION_AND_VALIDATION_2026-12-23/README.md`.

> **FC-ASYNC-03 bounded transfer pipeline semantics & failure assurance (2026-12-23 — provider multi-job failure hardening; RAMforge publication groups + fail-closed lifecycle + RTX failure injection; overlap/perf NO-GO):** forgeCORE provider branch `campaign/fc-async-03-expert-transfer-pipeline` / public `main` at **`391c627ca38f6f36b7b7358f69924686a5809206`** (implementation `8d7a2c5...`; evidence `666ffa9...`; native upstream pin `b13531` `517de4be...` and manifest `c6a3ac77...` 14/30 unchanged; additive version-1 contract unchanged). Provider changes harden multi-job identity/submission/failure accounting: identity allocated before retention/submission, submitted stats only after native transfer + fence, post-submit fence/uncertain-submission failures record coherent `FailedRetained` stats/history (reserved identity, full failed bytes, retained ownership, unresolved shutdown/process latch), `wait_timeout` overflow typed error, plus CPU multi-job/partial-failure child tests and RTX 3050 two-job concurrent lifecycle/fence/D2H test; provider validation CPU workspace **576/0/86**, strict CPU/CUDA Clippy/fmt/rustdoc, RTX targeted **16/0** (new multi-job + fence-failure injection + adjacent suites), docs 682/146 0 missing, fixtures OK; evidence `docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md`. RAMforge pin/constants updated to `666ffa9...` (native manifest/hash/digest unchanged; verifier re-passed) with code commit `c63311d0b6c47cfd0778843ea10c96b27bb04d53`: additive bounded publication groups in `CudaExternalExpertManager` (`CudaAsyncExpertTransferGroupSpec`/state/member/report/stats/snapshot/publish report, `begin_async_expert_transfer_group`, `begin_async_register_expert_slice_in_group`, `publish_async_expert_group`, `discard_async_expert_group`, group limit/report/snapshot, `async_expert_transfer_lifecycle`) establish explicit provider completion -> native registration -> explicit group publication separation, refusal of generic binding for unpublished group resources, cleanup barrier until publish/discard, partial-group `FailedRetained` with safe-member discard and retained failed reservation, idempotent publish/discard with stale-generation rejection, honest stage-wise cancellation dispositions, fail-closed refusal of sync registration/generic binding/overwrite/group operations after async failure, and release/drain retry metadata retention. Validation: CPU unit **2/0**; CPU and CUDA-linked workspace **1336/0/144** each; RTX 3050 `tiny-qwen2moe` F32 `cuda_external_experts_real` **6/6** including four-job group lifecycle/publish/decode parity `max |Δlogit| = 0.0`, pending-limit retry, partial/unpublished binding/cleanup barriers, discard, and real post-submit registration-failure child injection (conflicting native resource id 2: sibling registered unpublished/unbindable, failed member retained, budget 1024→512 after safe discard, cleanup incomplete); Clippy/check/fmt/verifier/docs checks passed; **pipeline overlap/scheduler/prefetch/performance, automatic publication, live cancellation, device-loss recovery, quantized/F16/BF16 async experts, real-model/NemoChonk and manual validation remain unsupported/untested/NO-GO; manual validation NOT TESTED.** Report/logs: `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/README.md`.
> **N3.1 NemoChonk bounded generation, runtime stability and generalized capabilities (2026-12-23 — reusable bounded-generation contract + sustained target campaigns; persistent session abstraction still next):** on current public baseline `626ed52` (FC-ASYNC-04 generic bounded CPU support preserved) with N3.1 code commit `d81c567` (provider pin `666ffa94...`, native `b13531` `517de4be...` + manifest `c6a3ac77...` unchanged; target artifact SHA/size/mtime unchanged): implemented model-neutral `bounded_generation` contract (typed per-request limits/timeout/cancellation/resource monitor with distinct anonymous footprint vs file-backed mapped-page limits, per-decode 262,144-logit finite/argmax/checksum + process/mapping/native observations, peak metrics, typed stop reasons/outcomes, observation validation, context dispositions) and `InferenceService::generate_bounded`/`recover_failed_context` on the existing forgeCORE service path; added target-scoped `n3-campaign` CLI/plan harness. Official target explicit campaign (23 requests, one model load, 137 s, 78 tokens) passed all: lengths 1/2/4/8/16 with deterministic outputs (`16 → "# 2. Sınıf Hayat Bilgisi Ders Kitabı 94"`), fresh-context repeats equal token IDs/text/full-vector checksums at 8/16, 2-token prompt same-context repeat equal after prefix-trim fallback, stop-token, pre-cancel, cancellation during prompt (4/14 prompt tokens) and generation (1 token), prompt timeout, immediate resource guard, sink failure, invalid token, and successful reuse after every failure; official text/streaming campaign (6 requests, 194 s, 32 tokens; ASCII/Unicode/whitespace prompts at 4/8 tokens) passed with stream pieces == report text == non-streaming provider decode and repeated/fresh checksum equality. NemoChonk hybrid native memory refuses partial prefix trim (`remove_range [1, inf)`), exposed and handled fail-safely by explicit clear-KV/full-prefill fallback; target prefix reuse remains unsupported (dense CPU fixture prefix reuse tested). Anonymous footprint stayed flat ~680.8 MB (<864.8 MB admission / 778.3 MB guard), file-backed resident pages tracked separately up to ~9.9 GB (12 GiB explicit limit), min host available >7.3 GB, unload terminated/mappings 2→0/errors empty/no leftover process. Workspace **1,347 passed / 0 failed / 147 ignored**; Clippy exit 0 pre-existing classes (new large-error boxed), diff/new-file/added-range formatting clean. **No CUDA/long-context/quality/performance/production claim; general/GPU/unbounded `nemochonk` remains NotYet/fail-closed; no provider/native change.** Report: `docs/research/N3_1_BOUNDED_GENERATION_RUNTIME_STABILITY_AND_GENERALIZED_CAPABILITIES_2026-12-23/README.md`.
> **N3.2 Sustained execution, runtime resilience and generalized model execution (2026-12-23 — generic execution session, emission accounting and sustained target session; hybrid prefix reuse remains unsupported):** on published baseline `a1b5046` (concurrent FC-ASYNC-05 preserved; mission started at `4c8f931`/N3.1) with N3.2 code commit `2a7ea64b41995429ee3ec2f8b9b69c5d656e15fa` (provider pin `391c627c...` from FC-ASYNC-05, native `b13531` `517de4be...` + manifest `c6a3ac77...` unchanged; target artifact SHA/size/mtime unchanged): generic `ExecutionSession` over existing `InferenceService`/`generate_bounded` (open/load/existing-ready, hybrid full-KV-reset-only vs dense-fixture prefix-reuse capability negotiation, session policy request/token/duration/resource limits and context reuse, typed admission/rejection codes, health/exhaustion/recovery states, request history/outcomes, context resets, provider-safe mapping-page release, unload, peaks/resource trend/emission totals) + request-level `ContextReusePolicy` (`FullKvReset` bypasses prefix/native cache/store; explicit `PrefixReuse` rejected when unsupported) + token-vs-text `GenerationEmissionEvent`/`GenerationEmissionSummary` including decoder finish trailing text delivered to sink + generic data-only `session_campaign` runner/CLI `session-campaign --confirm-bounded-session`; rebased cleanly onto public `a1b5046` (FC-ASYNC-05 preserved; provider pin `391c627c...`, native pin/manifest unchanged; pre-rebase 20/20 run archived as exploratory); official target session campaign (20 planned requests, one loaded session, final binary `e947b607...`, plan `max_requests=18`/160 generated tokens/1,000,000 ms/full reset, 835.3 s report / 836.6 s wrapper, 1200 s/1 GiB/778 MB anon wrapper guards, no breach): **20/20 expectations met** (18 accepted, 14 completed, 2 cancelled, 1 request resource-limit, 1 sink failure, 2 rejected unsupported-prefix/exhausted; 98 generated tokens, 50 prompt tokens, 112 emission events = 98 non-empty + 14 empty finish), deterministic 8/8 repeats + 24-token prefix + fresh repeat, text Hello/Unicode/whitespace, stop-token, pre/during-prompt cancel + recovery, sink failure + recovery, 2 fresh-context resets, mapping-page release 5.68 GiB→0.00 GiB then successful re-warm, request resource-limit + recovery, exhaustion at request limit 18; anonymous footprint flat ~649.4–649.4 MiB (<864.76 MB admission / 778.28 MB guard), report file-backed peak 7.78 GiB (wrapper file peak 7.83 GiB) <12 GiB, min host available 5.30 GiB wrapper / 5.40 GiB report (>1 GiB guard), unload terminated/mappings 2→0/errors empty RSS residual 222.0 MiB/no leftover; workspace **1,359 passed / 0 failed / 151 ignored** (rebased baseline a1b5046 1,354/0/148; +5 passing +3 ignored), Clippy exit 0 pre-existing warning classes, session fixture 3/3 + bounded fixture 3/3, native verifier/artifact unchanged; NemoChonk partial prefix KV reuse remains unsupported (provider handoff, full reset negotiated; explicit PrefixReuse rejected), native decode-fault injection unavailable (partially validated); no CUDA/long-context/quality/benchmark/production claim; general/GPU/unbounded `nemochonk` remains NotYet/fail-closed. Report: `docs/research/N3_2_SUSTAINED_EXECUTION_RUNTIME_RESILIENCE_AND_GENERALIZED_MODEL_EXECUTION_2026-12-23/README.md`.
> **N4.0 + N4.1 validation campaign (2026-12-28 — compile/fixture/workspace/JSON-lines validation passed; N4.1 borrow fix committed; GPU/hardware validation still deferred):** on baseline public `main` `a99b349dba12a6176b72d9b958e7c63deb1b320b` (N4.0 impl `00bab95d...`, N4.1 impl `1190397b...`), validation fixed genuine N4.1 compile defect `E0499` in `service_server.rs::lookup_session` (two mutable borrow patterns) in commit `441a3e5eeaee5b9fcdd721d367dd1f6e8c5ef7a3` (`fix(runtime): correct N4.1 session lookup borrowing and cleanup verification coverage`), applied scoped rustfmt to `service_server.rs`/`execution_session.rs`, reduced new internal Clippy warnings via targeted attributes/removed redundant closure, and added cleanup verification unit test covering errors/residual state. Results: `cargo check --workspace --all-targets --offline --locked` exit 0 (after fix); Clippy exit 0, 0 errors, 184 warning lines (pre-existing classes; initial 191); full workspace **1,405 passed / 0 failed / 160 ignored** (48 suites); focused unit tests service_server 10/0, execution_session 2/0, bounded_generation 14/0, session_campaign 2/0; dense CPU fixture pythia-70m Q8_0 bounded_generation_fixture 3/0, execution_session_fixture 8/0, prefix_reuse_matches_fresh_generation 1/0, service_cancellation_is_explicit 1/0; JSON-lines protocol campaign **124/124 assertions** (N4.0 37: seed/stop/validation/timeout/cancel/resource/report/context/mapping-release/prefix enabled-disabled/legacy rejection; N4.1 87: open/policy/identity/status/request streaming/budgets/exhaustion/reset/release/cooperative cancel/complete-cancel/cleanup/invalid IDs/transitions/direct bypass protection/restoration/prefix-reuse/failed-open/resource/time/request failure paths). Scoped rustfmt clean on touched runtime files; full-repo `cargo fmt --all -- --check` remains exit 1 due 1,064 pre-existing diff sections/15,592 lines (legacy CLI/lib drift); `git diff --check` exit 0. Native verifier `--skip-cuda` exit 0; pins/native manifest/source hashes/Cargo.toml/Cargo.lock unchanged; official validation binary SHA-256 `2912bc4eb92a9647040dcc44b81eedf0d26ea63d11469c0b655e2ddc9e2792ed`. **No GPU/CUDA/NemoChonk/DeepSeek/hardware workloads or benchmarks**; GPU/hardware validation, real-provider cleanup-failure injection, long-duration/concurrent session stress remain Deferred/Not tested; no performance/quality/production/hardware-readiness claim. Hub issue #59, Project #6 item `PVTI_lAHOBCifs84BwXpczhVpzjY`; report `docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`; full logs external `n4-validation-evidence/`. Next capability campaign recommended: optional separately authorized exclusive-GPU validation, or bounded single-context request queueing/session checkpoint-resume/branch integration over provider-owned state.

> **N5.0 bounded request scheduler over local JSON-lines service (2026-12-28 — implementation + CPU validation on N4 base; integrated main compile blocked by external forgeCORE `5e80585` errors):** RAMforge-only single-context scheduler module `request_scheduler.rs` + additive `scheduler_configure/status/submit/request_status/cancel` commands and async `scheduler_token/scheduler_terminal` events. Bounded queue (`max_queue` default 16, 1..=4096, waiting only), bounded terminal history (`max_history` default 64, 1..=4096), monotonic non-reserving request IDs, deterministic `fifo` and default `fair_share` (group `session:{id}:{key}` / `direct:{key}`, least cumulative served work `1+prompt_tokens+generated_tokens`, FIFO tie-break), queue-wait/execution deadlines, queued/active cancellation, session-budget enforcement via existing `ExecutionSession::execute_bounded`, cleanup/shutdown terminal drain, eviction counters, and fail-closed `scheduler_busy` for non-scheduler commands while active/queued; idle direct/session behavior and all N4.0/N4.1 compatibility preserved. Validation on baseline `789d7bb` (on N4 base `409b1b6`): build/check exit 0, Clippy exit 0/0 errors/183 warning lines, workspace **1,417 passed / 0 failed / 160 ignored**, focused unit tests 10/12/2/14/2, dense CPU fixture bounded 3/session 8/prefix 1/cancel 1, JSON-lines **100/100 N5 + 124/124 N4 regression**; binary SHA-256 `9af5169c...`. Concurrent public main advanced to `26a4970` (FC-PAGED-KV adoption, forgeCORE `5e80585`); N5 rebased `9d71a85`, RAMforge macro-hygiene compile bug fixed `ef5fb7a`; temporary 16-patch CPU native tree replay/build/verify passed and diagnostic temp-forgeCORE-patch integrated check exit 0, focused 10/12/2/14/2, JSON-lines 100/100 + 124/124. **Clean integrated build is blocked by 5 compile errors in external forge-core `5e80585` (`gpu_paged_kv.rs`: E0521 + 4×E0502)**; forgeCORE handoff issue https://github.com/NeonMC23/forgeCORE/issues/25 and `docs/handoff/FORGECORE_5E80585_COMPILE_FIX_HANDOFF_2026-12-28.md`; canonical forgeCORE/native not modified. GPU/CUDA/NemoChonk/DeepSeek/hardware validation Deferred/Not tested; no performance/production claim. Hub issue #61; report `docs/research/N5_0_BOUNDED_REQUEST_SCHEDULER_2026-12-28/README.md`; logs external `n5-validation-evidence/`. Next: repair/publish forgeCORE compile fix and re-run clean integrated validation.

> **FC-PAGED-KV native transactional contract adoption (2026-12-28 — source only, validation NOT EXECUTED; no runtime/hardware claim):** on RAMforge public baseline `409b1b6c8b3a86ba2c74e8d51d77c6447681894e`, adopted forgeCORE `5e805850d0e1eed7a5d6023e69f474b028791665` (native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + **16-patch / 30-file** series, manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; canonical native tree still old 14-patch, NOT rebuilt). Implemented: populated paged-KV fork now provider single transaction `gpu_paged_kv_fork_sequence` with placeholder/`sync_native_sequence_state`/`Memory::copy_seq` (`copy_kv_sequence`) workaround removed; fork/COW rely on provider mirror reconciliation (no source-generation rebind); generic Memory/state mutations (`clear`/`try_clear_kv`, `remove_kv_range`, state size/export/import) prechecked/refused under provider-owned paged-KV and all contiguous generation/probe/speculative/native-snapshot service paths fail closed; mirror-integrity/sync + mutation-integrity observations exposed in adapter/manager/service/snapshot; callback dynamic-expert cleanup uses provider atomic `unbind_expert_group` per tensor (no per-resource unbind) and external/dynamic safety observations propagated; D08 copy/COW reports/errors carry `CudaPagedKvOperationSafety`, distinguish `FailedRolledBack` from `FailedRetained`/`ProcessRestart`, retain reserved destination records and escalate paged-KV operational/service state to Failed when provider safety requires recovery/quarantine; updated tests/verifier/pin/documentation (tests unrun). **NOT EXECUTED:** no compile/build/Clippy/tests/native patch replay/ABI probe/benchmark/model/GPU/hardware/verification scripts; only `rustfmt --check` (parsed; reported formatting diffs), `git diff --check` and `sh -n` static checks ran; all source changes and updated tests unverified. Evidence: `docs/research/FC_PAGED_KV_NATIVE_TRANSACTION_ADOPTION_2026-12-28/README.md`. Hub issue #60, Project #6 item `PVTI_lAHOBCifs84BwXpczhVqFs8` Status **Review**.

> **N4.1 bounded ExecutionSession protocol over local JSON-lines service (2026-12-28 — reused ExecutionSession lifecycle/budget/admission/cleanup protocol, source-only, validation NOT EXECUTED; no provider/native change):** on published N4.0 public `main` `9d834918fe891beb229dd8d5b57ec6f85bfd6fa8` (N4.0 implementation `00bab95d683c4b6d8c109b01ba10d530b57815cb`; N4.0 remains unverified), implementation commit `1190397bfbb071e68a3e1ba9565784f3ad4a89bd` (`feat(runtime): add bounded execution session protocol to local service`); provider `fce6ffce...` / native `517de4be...` / manifest `c6a3ac77...` / artifacts unchanged; forgeCORE #20/#19 open, no new handoff. Selected limitation: N4.0 bounded requests were independent and N3.2 ExecutionSession (shared budgets, request association, exhaustion, reset/release/unload) was only reachable as a Rust API. Delivered single-active-session JSON-lines protocol reusing ExecutionSession: `session_open` (optional ExecutionSessionPolicy default 64 requests/full KV reset, protocol max_requests bound 1..=4096, monotonic process-local ID, adopts/loads service via existing open), `session_status` (snapshot + budget even when exhausted/failed), `session_request` (bounded fields, token streaming, done/cancelled/accepted error with stop reason or session_rejected typed rejection; record/bounded/budget/state/health), `session_reset_context` (ready/needs_context_reset only; invalid_session_transition otherwise; no exhaustion reset), `session_release_mapping_pages` (ready only), `session_complete`/`session_cancel` (existing unload cleanup, cleanup verification `cleanup_ok`, `session_cleanup_failed` on errors/residual, returns terminated service to direct mode, old ID invalid). Added read-only `ExecutionSessionBudgetStatus`/`budget_status()` (remaining requests/tokens/duration with saturating zero, attempts/rejections, configured resource thresholds, state/exhausted/exhaustion) and `into_service()` library API. While session active, read-only direct commands inspect session-owned service; mutating direct commands (`load`, `session`, `unload`, `stage_*`, `generate`, `generate_bounded`, `release_mapping_pages`) fail closed with `session_active` so budgets cannot be bypassed; N4.0/legacy behavior unchanged without a session. Typed error kinds: invalid_request, missing_session_id, no_active_session, invalid_session_id, session_active, invalid_session_policy, invalid_session_transition, session_open_failed, session_rejected, session_operation_failed, session_cleanup_failed, internal_state. No concurrent daemon/network/persistent session/queue/preemption/session fork/provider/native change; synchronous session_cancel acts between requests while existing cancel line handles cooperative in-flight cancellation. **Validation NOT EXECUTED** for N4.1 and N4.0: no tests, build/check, Clippy/lint, rustfmt/format check, benchmarks, model load/inference, CUDA/GPU or hardware validation ran; added unit tests/source changes unexecuted/unverified; exact future commands and representative JSON-lines exchanges archived in `docs/research/N4_1_BOUNDED_EXECUTIONSESSION_PROTOCOL_2026-12-28/evidence/` and external `n4-1-evidence/`. Contract: `docs/SERVICE_PROTOCOL.md`. Hub issue #58, Project #6 item `PVTI_lAHOBCifs84BwXpczhVpiWM`; report `docs/research/N4_1_BOUNDED_EXECUTIONSESSION_PROTOCOL_2026-12-28/README.md`. Next step: execute combined N4.0+N4.1 validation before further protocol surface.

> **N4.0 reproducible bounded request contract and local service exposure (2026-12-28 — additive seed/stop-token controls, JSON-lines `generate_bounded`/`release_mapping_pages`, `serve --prefix-reuse`; source-only, validation NOT EXECUTED by explicit mission prohibition; no provider/native change):** on published N3.9 public `main` `086bb279b51768fc027bcae8acb1b6417710cb81`, implementation commit `00bab95d683c4b6d8c109b01ba10d530b57815cb` (`feat(runtime): add reproducible bounded request contract and service protocol`); provider `fce6ffce...` / native `517de4be...` / manifest `c6a3ac77...` / artifacts unchanged; forgeCORE #20/#19 remain open, no new handoff. Selected generic limitation: JSON-lines `serve --stdio` could not invoke the existing bounded contract (timeout/resource guards, stop tokens, observation profile, context reuse, typed report) or release mapping pages; single/bounded/session-campaign paths lacked explicit sampling seed; legacy single-request paths lacked stop-token control; `serve` lacked `--prefix-reuse`. Implemented additive `GenerationControls` + `generate_with_controls`/`generate_from_tokens_with_controls` (optional `seed` chooses dedicated `StdRng` for non-greedy sampling, default thread-local RNG and greedy argmax unchanged; max 64 `stop_tokens` honored after EOS and not emitted; `GenerationStats.sampling_seed` serde-default), optional `seed` on `BoundedGenerationRequest`/`BoundedGenerationReport`/`SessionCampaignRequestSpec` and `requested_seed` on `SessionRequestRecord`, JSON-lines request fields with legacy `generate` rejecting bounded-only fields fail-closed, new `generate_bounded` streaming `token` + terminal `done`/`cancelled`/`error` with full bounded report, new `release_mapping_pages`, and opt-in `serve --prefix-reuse`; existing commands/defaults/single-model synchronous semantics and provider/native behavior preserved; no concurrent daemon/network/string-stop/grammar/runtime/performance/provider claim. **Validation NOT EXECUTED**: no tests, build/check, Clippy/lint, rustfmt/format check, benchmarks, model load/inference, CUDA/GPU or hardware validation ran; source and added unit tests are unexecuted/unverified (N3.9 results not inherited); exact unrun commands, expected checks and JSON-lines request set are archived in report/evidence. Hub issue #57, Project #6 item `PVTI_lAHOBCifs84BwXpczhVpUMI`; report `docs/research/N4_0_REPRODUCIBLE_BOUNDED_REQUEST_CONTRACT_AND_LOCAL_SERVICE_EXPOSURE_2026-12-28/README.md`. Next step: run the documented unexecuted validation first, then optionally add bounded `ExecutionSession` JSON-lines lifecycle/budget protocol.

> **N3.9 predictive residency, cache efficiency and sustained throughput (2026-12-27 — workload/cache characterization, opt-in working-set-first MoE cache priority, reuse-distance analytics, prefetch investigation, GPU hardware validation deferred; FC-ASYNC-13 rebase; no provider/native change, no overlap/prefetch/native-telemetry/GPU-throughput claim):** on mission-start public `f2d6def4780ee38c47d5c4b6dbcb4f9342907349` (FC-ASYNC-12 merged tree; N3.8 implementation `6f046a4481a153566e8e5dae40be30fccd5e48e1`, docs `50f455b9aab12681b0d1e0517e3c52e73ce9742c`), cleanly rebased onto concurrent public `877c849bbc227ba5d3909e60a12c06bd2cb1395f` (FC-ASYNC-13 fail-closed empty host-tensor verification + MoE-only tensor discovery count/pattern checks, code `999b08a8ca768bf44e1d24165516fc3abb3f4ebe`, preserved unchanged), final implementation commit `6ec23c6a93bb756b29d3de9ed853ea2c2125d80d`, official binary `9ae1212fe9f9e3517c2ddcb19c85f295584d3723a78131f7df188f3df6142ac2`; provider `fce6ffce74214aef90be996d4854395aaf85ca02` / native `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged; forgeCORE #20/#19 open, no new handoff. **GPU validation explicitly Deferred/Not tested:** user game held ~2.0–2.1 GiB of 4 GiB RTX 3050 (free ~1.4 GiB) and concurrent FC-ASYNC-13 records the user's direction not to interrupt gaming/ask for VRAM release and to defer GPU-dependent validation/performance measurements; N3.9 ran no NemoChonk/DeepSeek/external-GPU/CUDA-fixture hardware campaign and makes no GPU performance/lifecycle claim. Characterization: N3.8 external managed cache 66 experts / 220,594,176 B (41.08% of 512 MiB) / peak 220,594,176 B / hits 314, misses 66 (82.63%) / 0 evictions / 47 reused + 19 single-use experts (demand max 22, mean 5.76); FC-ASYNC-12 native host cache target 942,538,752 B / 282 slots vs balanced admitted 801,743,232 B / 238 slots (44-slot shortfall), native diagnostic decode hit rates 37.42%/42.48% on 8+32/8+64 vs prompt-heavy 0.36–5.56%, showing capacity-threshold/phase sensitivity. Bounded actual-NemoChonk-GGUF trace-driven CPU/disk bench (exploratory under shared host; 128 MiB cache, 16 tokens/448 windows, not live routing): demand-only 0/4,480 hits, recent-reuse/frequency 0 hits, lookahead 12/4,480 hits (40,108,032 B prefetched, no net I/O reduction, higher wall time) → no runtime prefetch added; validated external working set fits with zero evictions. Implemented generic opt-in `GpuMoeCachePriority` (`--gpu-moe-cache-priority balanced|working-set-first`; default `balanced` exact FC-ASYNC-12 50% floor; `working-set-first` allows consecutive extra MoE-only layers only down to a hard 25% non-expert device-byte floor to complete the one-token working-set cache target, fail-closed outside host-resident+auto-cache+auto-layers; priority/target-completed/non-expert fraction fields/notes exposed). Actual NemoChonk metadata validation at 3,722,772,480 B free: balanced F24/MoE-only 3..23/cache 801,743,232 B/target_completed=false; working-set-first F26/MoE-only 3..25/cache 942,538,752 B/target_completed=true/non-expert device fraction 4,734 bps/projected total 3,655,863,680 B within free. New additive RAMforge-managed cache analytics: `observed_reuse_events`, `observed_reused_experts`, reuse-distance sum/max/mean and buckets 1/2–4/5–16/>16 windows, `demand_physical_bytes_read`, per-entry `last_demand_window`/`last_reuse_distance_windows`, `PipelineCacheSummary` fields; unit assertions prove exact values. N3.8 opt-in adaptive pending-depth policy preserved unchanged (static default; external-only, no interaction with host-resident cache priority). Verification final tree: workspace **1,399 passed / 0 failed / 160 ignored** (48 suites), `gpu_execution::tests` 17/0, `expert_cache::tests` 14/0, actual-NemoChonk metadata test pass, dense fixture session 7/7, bounded 3/3, matrix 3 trials exit 0 identical outputs `[253,5347,273,253]` `" the capital of the"`, Full 18/18 snapshots/guard checks, Performance 12 safety/12 mapping skips/0 full/0 breaches (load ~11.4–12.0 recorded), CLI fail-closed, Clippy exit 0 (181 warning lines/176 located; one pre-existing too-many-arguments warning 20→21; literal-bool test warning fixed), scoped fmt only verified pre-existing drift, native verifier exit 0, artifacts unchanged, no leftover processes; Hub RAMforge #55 Done in Project #6. Limits: GPU hardware performance/lifecycle/DeepSeek-GPU/external-GPU/CUDA-fixture validation and working-set-first output parity/host CPU cost deferred; native MoE-cache runtime telemetry unavailable/null; transfer/compute overlap unsupported/not claimed; trace bench exploratory; no production/quality/manual claim (manual validation NOT TESTED). Focused report: `docs/research/N3_9_PREDICTIVE_RESIDENCY_CACHE_EFFICIENCY_AND_SUSTAINED_THROUGHPUT_2026-12-27/README.md`.
> **N3.8 evidence-driven adaptive execution and residency optimization (2026-12-25 — logits/argmax fast path, observed working-set intelligence, opt-in bounded adaptive provider-async residency, sustained validation; FC-ASYNC-11 baseline; no provider/native change, no overlap/auto-tuning/universal-acceleration/prefetch/parity claim):** on public baseline `a3e8121bf7cd8c98f68ecdd25db27147fcc34ab1` (FC-ASYNC-11 merged tree: code `80a5f7f91d854dc3269b1e2f2167aec21f6da7dd`, docs `03d09c0`), with implementation commit `6f046a4481a153566e8e5dae40be30fccd5e48e1` and official binary `c939dab3c343a9f675cb1ceffc4beb8d11c82818f2f1c0b2571df30edf164caf`; provider `fce6ffce74214aef90be996d4854395aaf85ca02` / native `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged; no rebase required, no new forgeCORE handoff (#20/#19 remain open). `analyze_logits` now performs one branch-light traversal with an unrolled FNV-1a checksum over f32 little-endian bits (identical checksum/finiteness/min/max/argmax/tie behavior; edge assertions extended in `analyze_logits_matches_legacy_passes_and_preserves_checksum`), and bounded generation reuses the validated greedy argmax once instead of rescanning the vocabulary; non-greedy sampling and fail-closed finite checks are unchanged. Controlled interleaved paired dense-fixture A/B (N3.7 test binary vs N3.8 final tree, 3 pairs, loadavg 3.48–3.53, GPU baseline 166 MiB): Performance request median **47.38→24.70 ms (-47.9%)**, decode observation **22.75→4.07 ms (-82.1%)**, observation overhead **24.02→5.26 ms (-78.1%)**, generation throughput **87.33→173.26 tok/s (+98.4%)**, provider decode wrapper only -3.3%, preflight (+0.003 ms) and pipeline bookkeeping (0.020 ms) negligible; Full request **116.97→96.81 ms (-17.2%)**; outputs/token IDs/checksums identical, context reset/unload clean. Final-tree matrix 3 trials identical outputs, Full 18/18/18 full/fresh, Performance 12/12/12 safety snapshots/0 full/12/12/12 mapping skips, 0 unavailable breaches. Residency intelligence: `ExpertCacheStats` tracks observed unique-demand experts/bytes and peak resident bytes; `PipelineCacheSummary` exposes working-set pressure (`observed_working_set_capacity_bps`, not clamped); NemoChonk external 66 experts / 220,594,176 B (4,108 bps = 41.08% of 512 MiB) / peak 220,594,176 B / hits 314 / misses 66 / evictions 0; lifecycle external 10 experts / 33,423,360 B / 622 bps; native host-cache telemetry remains unavailable/null (configured bytes and verified native placement/readback distinct; CPU paths N/A). New `AdaptiveResidencyPolicy` (default disabled, bounds 2..=16, hard ceiling 64) is opt-in via `--gpu-adaptive-residency` only for `DeviceModelExternalResidency`; disabled path preserves N3.7 static counters exactly; enabled per-window effective pending depth clamps explicit bounds by admitted staging bytes/largest slice/window items/provider 64-job ceiling, grows only after observed non-blocking completion reaping with zero blocking/failure deltas, shrinks on observed blocking/failure, and records per-window decisions plus stats/policy/JSONL counters keeping requested/admitted/static/runtime-selected/provider-proof/residual distinct. Hardware validation: tiny-qwen2moe adaptive drain 39/39 jobs, 6 windows, bounds 1..=4/static start 2, effective 2→4, grow1/shrink0, polls17/reaped17, blocking0, clean residual/budgets; static progress drain preserved (27/27 jobs, polls19/reaped19, blocking0); NemoChonk external static vs adaptive (2 trials each, reversed order) all exit0/no breach/clean unload with identical greedy `[1035,1032,1050,1046]` `# 2.`, 760/760 jobs, 1,270,087,680 B/trial, 38 publication groups/trial, 0 failed; adaptive grew 4→8→16 (2 steps/38 windows), polls/reaped 608→172 with 0 blocking, staging peak 6,684,672→26,738,688 B (<67,108,864 B limit), cache hits314/misses66/evictions0/working-set66/220,594,176 B; wall elapsed 123.60/47.05 vs 55.88/47.54 s was shared-host/Inconclusive (no universal speedup claim; static default retained). Final-tree sustained: NemoChonk 5 strategies×2 (CPU bounded 52.32/110.21 s; host auto-default 40,108,032 B cache 27.48/30.29 s; cache512 536,870,912 B 28.46/35.29 s; external static 55.88/47.54 s; external adaptive 123.60/47.05 s; native cache telemetry unavailable/null) and DeepSeek 2×2 (CPU bounded 8.59/9.43 s, GPU host-auto 9.39/11.70 s with 984,023,040 B configured cache; CPU/GPU divergence deterministic, parity Inconclusive) all exit0/no breach/clean unload; lifecycle 4/4 (CPU bounded/host-cache256/external static/external adaptive; model 1→2, context generation 1→2→3, policy effective null before first decode and before reload decode/set after post-reset decode, clean unloads/mappings 0/errors none/stage released, provider safety healthy, external residual zero/clean; adaptive first context 4→8 2 windows grow1, post-reload effective4/1 window/polls16). Verification: staging 12/12, callback failure injection 1/1, provider async progress drain 1/1, adaptive drain 1/1, external async regression 6/6 (full ignored cuda file 3 passed + 1 pre-existing unregistered-`qwen2moe` service-gate failure, not acceptance), workspace **1,393 passed / 0 failed / 159 ignored** across 48 suites, session fixture 7/7, bounded fixture 3/3, Clippy exit 0 (180 warning lines/175 located, same total; one pre-existing arg-count warning 19→20; clamp-like warning fixed), scoped fmt clean except verified pre-existing `ramforge-cli/src/main.rs`/`expert_cache.rs`/`lib.rs` drift, native verifier exit 0, provider/native/artifact hashes unchanged, no leftover processes; Hub RAMforge #53 Done in Project #6, forgeCORE #20/#19 open. Limits: native MoE-cache runtime telemetry unsupported/unavailable, transfer/compute overlap unsupported/not claimed, provider-native fault injection/device-loss/preemptive cancellation untested, speculative prefetch/retention not justified by fitting working set, shared-host timings recorded per run, short deterministic workloads only/manual validation NOT TESTED. Focused report: `docs/research/N3_8_EVIDENCE_DRIVEN_ADAPTIVE_EXECUTION_AND_RESIDENCY_OPTIMIZATION_2026-12-25/README.md`.
> **N3.7 sustained hybrid execution, residency intelligence and asynchronous progress (2026-12-25 — performance diagnosis, residency observability, bounded async progress, sustained validation; FC-ASYNC-10 rebase; no provider/native change, no overlap/auto-tuning/universal-acceleration claim):** on mission-start N3.6 public baseline `b67e56eb8108922612921e585ae1680d21c814c4`, rebased cleanly onto concurrent public `0a5c3ac6f8fb5a3df310a9dd0fb9eb2714ed0106` (FC-ASYNC-10 code `b668801b83e1b8c67d3bee7bfb5e69ef891522f8`, docs `f5285e8`), with implementation commit `285495747d2cd5f2c1506486ca619fad24390bd6` and official binary `516b006e8c4d21dcab51186ad054d32c2d94351296e25fb4b9bca27693dd5fef`; provider `fce6ffce74214aef90be996d4854395aaf85ca02` / native `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged; all official evidence recollected on the rebased tree, pre-rebase evidence archived under `exploratory-contended/pre-rebase-fc-async10/`. Performance re-diagnosis decomposed N3.5→N3.6 official fixture logs: every component scaled (provider decode wrapper +7.2–12.9%, checkpoint/resource observation +10.6–30.9%, sampling +5.5–17.6%, tokenization +6.0–18.4%, unattributed wrapper +11.9–20.9%, throughput −5.3–−14.1%) alongside much lower host swap-free/available memory, while N3.7 pipeline bookkeeping is only 0.022–0.026 ms/request; `Performance` boundary observations without an active file-backed limit now use a cheap guard-only snapshot preserving process/host guard fields (Full and active file-backed limits retain full `/proc/self/smaps*` + native memory diagnostics), request preflight uses one live provider-safety/residual check plus static revalidation, successful bounded outcomes skip a failure-only safety sample, and timing gains `preflight_ns`/`hybrid_pipeline_ns` plus nearest-rank session latency distributions. Residency/cache intelligence adds `PendingCommit`, native pending/standby layer IDs, native-readback active/pending/standby/pool staged residency entries, RAMforge-managed external cache window/demand-load/prefetch/utilization counters, non-blocking pending-transfer progress query state and provider overlap capability (`Some(false)` from native staging state), and provider-async progress/reap/blocking-drain counters; native MoE-cache runtime occupancy/hits/misses/evictions/uploads/direct-I/O remain unavailable/null with explicit reason (never zero). Provider/native inspection confirmed `GpuExpertTransferJob::query()` is terminal-only, `in_flight_cancellation=false`, callback demand handler synchronous, and `llama_staging_state.transfer_compute_overlap_supported=0`; N3.7 adds deterministic bounded progress-aware drain (poll pending jobs; retire a `Completed` job through provider `wait()` completion proof before FIFO blocking) with no overlap claim and exact forgeCORE #20 refinement (comment 8049377072 + `provider-handoff-n37-refinement.md`; #19 distinct). No automatic strategy/thread tuning, silent fallback, speculative prefetch or future-routing heuristic; FC-ASYNC-09 auto cache default exercised explicitly on NemoChonk auto-default and DeepSeek host-auto. Final rebased-tree official evidence: dense fixture 3 trials outputs `[253,5347,273,253]` `" the capital of the"` identical, Full 18 full/fresh vs Performance 12 safety/0 full/12 mapping skips, zero unavailable breaches; Performance preflight 0.093–0.104 ms vs Full 6.30–8.29 ms, raw request comparisons Inconclusive (shared host made native decode 20.5–57.6% and observation 9.8–77.9% slower than N3.6 baseline; Performance -0.5–+8.1% / Full +34.9–+60.5%; Performance unattributed wrapper residual 9.50–9.74→2.18–2.41 ms); sustained fixture 3 trials identical outputs/reset success, Performance p50/p90/p95/p99 53.91/58.44/71.70/80.54 ms vs Full 170.58/196.61/197.69/212.10 ms, preflight p50 0.096 vs 6.846 ms; RTX 3050 NemoChonk 6 strategies ×2 all exit 0/no breach/GPU 47 MiB boundaries/clean unload/deterministic `[1035,1032,1050,1046]` `# 2.` (elapsed t1/t2: CPU bounded 117.01/112.67 s, host auto-default 25.58/25.02 s 534,773,760 B configured cache, cache256 40.09/36.23 s, cache512 26.78/25.12 s, layers8 74.21/73.17 s, external-auto 89.86/85.54 s with 512 MiB RAMforge-managed cache 220,594,176 B/66 entries, 760/760 async jobs 1,270,087,680 B 0 failed 38 groups, polls/reaped/blocking 608/608/0, max pending 4, history 64/696, residual clean; GPUs 47–3511 MiB, min host 5.80–7.19 GiB, anon peak 0.634–1.131 GiB within admission); DeepSeek 2×2 clean exercising FC-ASYNC-09 auto default (GPU 984,023,040 B cache, 3 entries=2 verified+1 logical, 9,527,361,536 B host experts; deterministic within strategy; CPU `\n\n#include` vs GPU `\n    ],\n` divergence, parity Inconclusive); lifecycle 3 clean runs (CPU/host-cache/external 10.5/13.8/17.3 s; model 1→2, context gen 1→2→3, effective null before decode/reset/reload then set after verified decode, unload terminated/mappings 0/errors empty/residual clean/stage released, safety healthy); hardware staging 12/12 incl. pending/standby residency + progress/overlap-capability test, tiny-qwen2moe callback failure injection 1/1, provider async progress drain 1/1 (27/27 jobs, max pending 2, polls 21, reaped 17, blocking 2, clean residual), external async regression 6/6 (full ignored file 2 pass + 1 pre-existing `qwen2moe` gate failure). Verification: workspace **1,389 passed / 0 failed / 158 ignored** (48 suites), session fixture 7/7, bounded fixture 3/3, Clippy exit 0 (180 warning lines/175 located, pre-existing classes), scoped fmt clean except pre-existing `lib.rs` module ordering, native verifier exit 0, provider/native/artifact hashes unchanged, no leftover processes; Hub RAMforge #50 Done in Project #6, forgeCORE #20 refined/open, #19 open. Focused report: `docs/research/N3_7_SUSTAINED_HYBRID_EXECUTION_RESIDENCY_INTELLIGENCE_AND_ASYNCHRONOUS_PROGRESS_2026-12-25/README.md`.
> **N3.6 End-to-end hybrid execution pipeline and expert residency orchestration (2026-12-24 — operational orchestration/observability over unchanged provider contracts; FC-ASYNC-09 rebase; honest native-cache telemetry limit; no auto tuning/overlap/parity/acceleration claim):** on mission-start N3.5 public baseline `d5b74e551b883bce0c63d11f89abb6a182b70e27`, rebased cleanly onto concurrent public `17c6584d068eadde2297faeb9be8b1d2a4d35875` (FC-ASYNC-09 docs, code `883d2bd8deaebba82a09aa76d61b6c896b44e39a`), with implementation commit `00ff65dcf51ee558dd0f66f41d10ff464a83df64` and official binary `f4c2e4ddfd91f9b73022ec12ed2779c152babfa6541e5dedbba584d4ff3c90cb`; provider `fce6ffce74214aef90be996d4854395aaf85ca02` / native `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged. New `hybrid_pipeline` module defines schema-v1 stages/residency states+verification authorities/cache+transfer+staging summaries/deterministic demand scheduler/error classifiers/bounded 128-event ring/counters, exposed in `ServiceStatus`, `ExecutionPolicyReport`, `ExecutionSessionSnapshot`, `BoundedGenerationReport.hybrid_pipeline`, unload report and JSON-lines `hybrid_pipeline`/`stage_prepare`/`stage_commit`/`stage_abort`. External CUDA bridge records per-window admit/reuse/evict/wait/reject/cancel/release/skip/failure/cleanup and provider-async drain-wait backpressure without duplicating provider ownership; staged-layer pipeline integrates prepare/commit/abort/transfer/wait/failure counters and fixes abort to wait on the staging engine only when a device transfer was actually submitted (async-host-read cancellation safe); request preflight fails closed on bridge residual state/provider quarantine; load/context/reset/recovery/unload/reload reconcile residency and reset execution observation; provider-native MoE cache occupancy/hits/misses/evictions/direct-I/O remain unavailable/null with configured/admitted bytes separate (read-only, never zero), external RAMforge-managed cache vs provider-reported callback state vs verified native readback/placement kept distinct; no automatic strategy/thread selection or silent fallback. FC-ASYNC-09 changed CLI default host-resident cache behavior to geometry-derived auto when no explicit cache MiB is supplied; N3.6 NemoChonk explicit cache256/cache512/layers8 runs pin explicit 256/512/256 MiB, while DeepSeek GPU host-auto intentionally exercises the public auto default. Official validation on rebased final tree: dense fixture 3 trials outputs/token IDs identical (`[253,5347,273,253]`, `" the capital of the"`; Full 18 full/fresh, Performance 12 safety/0 full; observed request +6.7–11.9% Performance/+9.3–16.5% Full under quiet host, explicitly not a speedup claim); RTX 3050 NemoChonk 5 strategies ×2 all exit 0/no breach/admitted/config-verified/within-admission/clean unload with identical greedy outputs (`[1035,1032]` `"# "`, `[1266,1035]` `"\n\n#"`), context reset resets native-execution observation then sets after decode and unload releases/reconciles entries, external 448 demand windows/trial/320 async jobs/534,773,760 B/0 failed/16 publication groups/256 pending-limit waits/64-entry history 256 evictions/clean residual; median elapsed cache512 19.01 s, cache256 25.11 s, CPU bounded 31.11 s, layers8 33.33 s, external 38.17 s (host loadavg 3.21–5.01 vs N3.5 2.19–3.18; performance comparison Inconclusive); DeepSeek 2×2 clean (public auto-cache default selects 28 effective GPU layers/27 transformer+output, 26 routed/9,527,361,536 B host-resident experts, 984,023,040 B admitted cache, GPU peak 1827 MiB within admission; pipeline 3 entries=2 verified+1 logical, native cache telemetry unavailable/null; CPU/GPU explicit tokens and prompt text (`" de l'article"` vs `" de l’article"`) differ deterministically, parity Inconclusive); lifecycle 3 clean runs (CPU bounded, host cache256, external; decode→context reset→unload→reload→decode→unload; ctx generation 1→2→3, reload 1, unload 2, effective null before decode/reset/reload then set after decode, mappings 0/errors empty/safety clean/external residual clean). Hardware tests: staging 11/11; tiny-qwen2moe callback direct-bridge failure/stale/partial/budget/cleanup 1/1 (full ignored file 1 pass + 1 pre-existing unregistered-`qwen2moe` service-gate failure, not a N3.6 regression); external async regression 6/6. Verification: workspace **1,388 passed / 0 failed / 155 ignored** (48 suites; N3.6 +7 passed/+1 ignored plus upstream FC-ASYNC-09 +1 passing), session fixture 7/7, bounded fixture 3/3, Clippy exit 0 with 178 warning lines/177 located (minor new style/call-site warnings; no errors), pre-existing repo-wide fmt drift only (changed files formatted except already-unformatted `lib.rs`; `git diff --check` clean), native verifier exit 0, provider/native/artifact hashes unchanged, no leftover processes. Pre-rebase (old binary `0b683178...`), FC-ASYNC-09 default-cache misfire and earlier contended/aborted attempts archived under external `exploratory-contended/` and excluded; official runs had no competing GPU compute process. Focused handoff forgeCORE #20 (`FC-N3.6-01`, proposed native MoE cache observation API + staged-layer observability; distinct from #19/#14/#1 and RAMforge #10; no authorization); Hub tracking RAMforge #49 Done in Project #6. Report: `docs/research/N3_6_END_TO_END_HYBRID_EXECUTION_PIPELINE_AND_EXPERT_RESIDENCY_ORCHESTRATION_2026-12-24/README.md`.
> **N3.5 Cross-repository runtime contract reconciliation and hybrid execution consolidation (2026-12-24 — 9-domain ownership trace, provider R15 safety mirror/fail-closed gates, requested/admitted/native-effective/effective consistency, placement/budget/residency/staging verification, bridge residual/close + unload/Drop safety, decode-failure quarantine propagation, Performance mapping-skip without active file limit, focused forgeCORE timing/transfer/safety handoff; no provider/native/pin change, no auto tuning or universal acceleration claim):** on concurrent public baseline `8987e442ddc873d431ffdad99d207dba21117568` (FC-ASYNC-08 docs + `f0c5e4f` generic GPU MoE sampling) with implementation commit `2a3eae5d38f6da959c37c463ecd5de2e34ef18e7` and official binary `3d741e2842429006508d1a873c48207b95743d5dfa9aa964324d3714294e00c0`; provider `fce6ffce74214aef90be996d4854395aaf85ca02` / native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged; official evidence rerun on rebased tree. Trace covers native allocation/identity, generations/leases/retention, sync/completion/async work, copy/fork/COW/quarantine, host staging/transfers/expert residency, admission/policy/scheduling/fallback, timing/diagnostics/observations, failure/cancellation/shutdown and handoffs. RAMforge adds live read-only serializable `ProviderSafetyObservation` (context/model/process R15 snapshots) with missing-observation/quarantine/restart fail-closed gates in create_session/recover/configuration; adapter-boundary decode batch counters and `NativeExecutionSummary`; strict requested/admitted/`native_effective_strategy`/`effective_strategy` separation (effective requires verified configuration + native placement/strategy/residency + successful decode on current context; context reset resets observation); explicit `GpuLayerSelectionMode` (`explicit`/`auto`); expanded `ExecutionConfigurationSummary` + `ExecutionPlacementSummary` + `StrategyMemoryEnvelope` + `ProviderAsyncExpertSummary` (admitted vs observed model/context/compute/MoE cache/host-expert/staging/layers, verification issues, provider transfer lifetime counters vs bounded 64-entry history sums labeled non-lifetime); bridge `CudaDynamicExpertResidualState` gating create/recover and extended `close` checks; unload always drops session/model then closes attached bridge with safety-before/after and post-close residual reports, `Drop` ordering; decode-failure quarantine propagation across bounded/legacy/paged-KV/probes/speculative paths; JSON-lines `provider_safety`; `CheckpointObservationPolicy::skip_mapping_without_active_file_limit` Performance-only mapping skip with explicit skip counter (active file-backed limits retain fail-closed fresh/reused mapping observation; Full retains full/fresh diagnostics). Official results: fixture N3.4→N3.5 3 trials Performance checkpoint `19.57/19.77/20.84→0.73/0.75/0.78 ms` (-96.2/-96.3%), obs `40.25/40.76/43.31→22.34/21.78/23.20 ms` (-44.5/-46.6%), request `77.46/66.58/65.74→60.27/48.34/45.58 ms` (-22.2/-27.4/-30.7%), gen `58.82/69.67/71.40→77.17/100.20/108.11 tok/s` (+31.2/+43.8/+51.4%), outputs/checksums identical, Full near-flat with 18 full/fresh snapshots; target CPU paired 2 trials with active 12 GiB file-backed limit kept mapping guards (8 safety/5 fresh+3 reused/0 skip/0 unavailable, max reuse 4.45–4.88 ms), checkpoint within noise, identical `[1035,1032,1050,1046]`/`# 2.`, no breach; RTX 3050 NemoChonk 5 strategies ×2 all exit 0/no breach/admitted/config-verified/clean unload with greedy outputs identical: cache512 median 16.56 s (23/41 layers, 16 routed/27,380,416,512 B, 512 MiB cache, native GPU 3,501,740,928 B within 3,837,354,624 B), cache256 19.19 s (13/41, 8 routed/13,690,208,256 B, native GPU 2,327,500,928 B), CPU bounded 24.96 s, layers8 explicit 27.63 s (8/41, 4 routed/6,845,104,128 B), external auto 30.98 s (4/41, 0 host experts, native GPU 2,970,164,224 B; async 320/320 jobs/534,773,760 B, 0 failures, 16 publication groups, 64/64 bounded history entries with 256 evictions, post-close residual clean); non-greedy sampling accepted on GPU / rejected on CPU per public `f0c5e4f`; no GPU speedup/regression claim due storage/2-trial variability. DeepSeek 2×2 CPU/GPU host cache (8/28 layers, 7 routed/2,687,500,288 B, 256 MiB cache, native GPU 582,734,336 B within 980,355,072 B) prompt text matches, explicit-token CPU/GPU divergence remains Inconclusive parity. Lifecycle 3 runs (CPU bounded, GPU host cache, GPU external; decode→`session` context reset→unload→`load` reload→decode→unload) all exit 0/no breach, safety healthy, effective null before decode/reset/reload then effective after decode, mappings 0/errors empty/residual clean external. Verification: workspace **1,380 passed / 0 failed / 154 ignored** (48 suites; +6 unit +1 ignored fixture vs N3.4), Clippy exit 0 with identical pre-existing warning/file counts, session fixture 6/6, bounded fixture 3/3, guard fixture 2/2, fmt check only pre-existing baseline diffs (untouched module/export ordering and soak helpers), native verifier exit 0, provider/native/artifact hashes unchanged, no leftover processes. Focused handoff forgeCORE #19 (`FC-N3.5-01`: `provider-handoff-timing-observability.md`, distinct from #14/#1/RAMforge #10; no implementation authorization); Hub tracking RAMforge #47 Done in Project #6. Report: `docs/research/N3_5_CROSS_REPOSITORY_RUNTIME_CONTRACT_RECONCILIATION_AND_HYBRID_EXECUTION_CONSOLIDATION_2026-12-24/README.md`.
> **N3.4 Execution guard optimization, hybrid GPU performance and adaptive runtime policy (2026-12-23 — safety-checkpoint policy, strict fail-closed observations, provider timing separation/handoff, generic execution policy and clean RTX 3050 campaign; no full-GPU/overlap/long-context/auto-tuning claim):** on published baseline `a6e3020` (N3.3 code `143d3b3`, issue #43 closed/Done) rebased cleanly onto concurrent FC-ASYNC-07 public `339419b219b5e9a9ba3024c3dfc7f365ac0cffe0` (code `dc2c10d`, docs `7043ffe`/`339419b`; provider `fce6ffce74214aef90be996d4854395aaf85ca02`, native `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + manifest `c6a3ac77...` and artifacts unchanged) with N3.4 code commit `133cc0a26fe794d094b89db1fad491e5fe99ba51` and official binary SHA-256 `489c75bafa3182329845d7506d8995837b211e6c51d7fe7b9c6908ae854e8f81` (pre-rebase N3.4 runs on `a6e3020`+code `2c456e3`/binary `5d355270...` archived as exploratory and excluded): `bounded_generation` adds safety guard snapshots (`/proc/self/status`+`/proc/meminfo`), `ResourceObservationKind`, explicit `CheckpointObservationPolicy` (Performance: safety snapshots + mapping reuse only same generation/≤1 s/≤1 reuse with decode/context invalidation; Full: full/fresh), `CheckpointObservationStats`, strict `check_generation_resource_limits_strict` failing closed with `ObservationUnavailable`; `page_residency` canonical mapping targets; `performance` adds provider call vs synchronize split, RAMforge stage/unattributed residual methods, `ProviderTimingObservation` (explicitly unavailable native compute/logits copy with reason/source) and extended configuration readback; `inference_service` integrates policy-aware monitors/invalidation/timers; new `execution_policy` module + session snapshot + JSON-lines `execution_policy` separates hardware observations, provider capabilities, model requirements and RAMforge policy with requested/admitted/effective strategy and explicit-selection-only/no-auto-switch/no-auto-tuning policy. Fixture N3.4 vs N3.3 reference (pythia-70m, 3 trials, quiet host): Performance request -13.2..-19.3%, checkpoint obs -38.9..-42.6%, obs overhead -23.8..-26.7%, generation +17.3..+27.2% at threads 1/2/4, full/fresh semantics unchanged, outputs/checksums identical; target NemoChonk paired CPU sessions (2 trials each, 2 threads, loadavg 2.5–3.0): Performance checkpoint `901.6/910.6→274.2/264.5 ms` (69.6–70.9% lower), release `715.7→193.6 ms`, total observation `960.0/967.3→331.1/322.2 ms` (-65.5/-66.7%), max reuse age 4.5–4.6 ms, 8 safety snapshots/request (Full 10 full/fresh, 0 reuse, 5 invalidations), all exit 0/no breach/5-of-5 expectations with identical `[1035,1032,1050,1046]` `# 2.`. Focused forgeCORE handoff (`provider-handoff-timing-contract.md`) proposes additive opt-in `decode_timed` phases; no provider/native change. Controlled RTX 3050 guarded campaign (equivalent 2-token requests/session/budgets; 5 strategies × 2 trials reversed order; loadavg 2.5–3.2, clean 47 MiB GPU baseline; wrapper timeout 600 s, host ≥1 GiB, anon footprint guard, GPU free stop 256 MiB): all 10 runs exit 0/no breach/admitted/within-admission/clean unload, greedy outputs `[1035,1032]` `# ` and `[1266,1035]` `\n\n#` identical across strategies, non-greedy identically configuration-rejected; session times t1/t2: CPU bounded 24.00/21.01 s, host auto cache256 15.11/18.06 s, cache512 15.41/15.60 s, explicit layers8 22.57/24.54 s, external auto 27.02/26.02 s; cache256 13/41 entries (12 transformer+output), 8 routed layers/13,690,208,256 B host experts/255 MiB cache/hits 179 misses 941; cache512 23/41 (22 transformer 18–39+output), 16 routed layers/27,380,416,512 B/510 MiB cache/hits 415 misses 1825/native GPU 3,501,740,928 B within 3,595,088,512 B operational (+268 MB headroom); layers8 = layers 33–39+output (7 transformer, 4 routed, 6,845,104,128 B); external 4/41 (3 transformer, 0 host-resident experts, host required 1,798,944,768 B); no universal acceleration claim. DeepSeek CPU/GPU clean campaign: GPU host auto 8/28 entries (7 transformer+output), 7 routed layers/2,687,500,288 B host experts/255 MiB cache/native GPU 582,734,336 B within 711,919,616 B operational +268 MB headroom, hits 197 misses 769; text output matches CPU/GPU, explicit-token CPU/GPU differs as published quantized-kernel behavior (Inconclusive parity). Verification: workspace **1,374 passed / 0 failed / 153 ignored** (48 suites; FC-ASYNC-07+4 N3.4 tests), Clippy exit 0, session fixture 5/5, bounded fixture 3/3, native verifier exit 0, provider/native/artifact unchanged, no leftover process; report/evidence: `docs/research/N3_4_EXECUTION_GUARD_OPTIMIZATION_HYBRID_GPU_PERFORMANCE_AND_ADAPTIVE_RUNTIME_POLICY_2026-12-23/README.md`.
> **N3.3 Practical inference, performance and runtime optimization (2026-12-23 — generic performance observability/config summaries, Performance observation profile, controlled CPU configuration matrix; target latency remains file-backed I/O dominated):** on published baseline `bc17c91` (N3.2 preserved; mission started there) rebased cleanly onto concurrent public FC-ASYNC-06 (`9128231` code + `7ce1ac9` docs; provider pin `fce6ffce...`, native `b13531` `517de4be...` + manifest `c6a3ac77...` unchanged; target artifact unchanged) with N3.3 implementation commit `143d3b304557e757559dae36df6976d7c4f27e0f`: generic `performance` module (`ObservationProfile::{Full,Performance}`, `GenerationTimingBreakdown`, `LatencySummary`, `GenerationPerformanceSummary`, `SessionPerformanceSummary`, `ExecutionConfigurationSummary`) + single-pass logits analysis (`analyze_logits`) + per-record/session timing, inter-token latency, storage/fault and requested-vs-effective configuration readback in `ExecutionSession`/`session-campaign` plans (`observation_profile`); Full preserves N3.1/N3.2 observation surface, Performance keeps all logits correctness and resource/cancellation/timeout guards while removing redundant per-decode process/mapping/native snapshots and adjacent duplicate prompt checkpoints; fixture (pythia-70m gptneox, 3 trials x 5 warm requests, threads 1/2/4): Performance vs Full at threads=2 reduced request 117.0→81.9 ms (30.0%), raised generation throughput 37.18→55.14 tok/s (48.3%), reduced observation overhead 89.7→55.6 ms (38.0%); threads=4 roughly matched/best on fixture; single-pass logits analysis median 19.24→14.49 ms (1.33x, 24.7% less) for 262,144 logits; official target NemoChonk session matrix (threads 1/2/4 x 2 trials, 5 requests/run, bounded CPU full-KV reset, final binary `295e36a4...`, provider `fce6ffce...` from concurrent FC-ASYNC-06 preserved, native pin/manifest unchanged): all runs exit 0/no breach, all 5/5 expectations met with identical `[1035,1032,1050,1046]` `# 2.` outputs/checksums, mapping-page release verified and unload terminated/mappings 0/no leftover; target Performance profile reduced warm-request observation overhead by 49% (threads=2: 1835→938 ms; decode resource sampling 661→0 ms), with target latency dominated by file-backed weight faulting/page-cache variability (storage reads varied widely across runs; fixture supplies the controlled throughput comparison); DeepSeek-Coder-V2-Lite `deepseek2` MoE bounded-CPU session (2 trials, 2/2 expectations, deterministic `[185,185,2]` `\n\n#`, Performance profile removed ~0.18–0.19 s per-request decode resource sampling); anonymous footprint stayed ~680.9 MB (<864.76 MB admission/778.28 MB guard), file-backed peaks tracked separately, workspace **1,368 passed / 0 failed / 153 ignored** (48 suites; rebased baseline FC-ASYNC-06 1,361/0/151; N3.3 adds 7 passing +2 ignored), Clippy exit 0 pre-existing classes, session fixture 5/5 + bounded fixture 3/3; no CUDA run in N3.3 (GPU feasibility cites published FC-ASYNC-05/06 evidence); no long-context/quality/production claim; provider/native/artifact unchanged. Report: `docs/research/N3_3_PRACTICAL_INFERENCE_PERFORMANCE_AND_RUNTIME_OPTIMIZATION_2026-12-23/README.md`.
> **FC-ASYNC-05 generic GPU MoE execution, expert residency and first genuine CUDA target inference (2026-12-23 — partial CUDA NemoChonk inference validated through reusable GPU/MoE and provider async expert-residency mechanisms):** on RAMforge public `4c8f931` (provider baseline `666ffa94...`, native `b13531` `517de4be...` + manifest `c6a3ac77...` 14/30 and CUDA digest `a64c20eb...` unchanged), code commit `d1e32d01fa61dc7f3f44a8a9ce56a35ffd853f8e` adds generic `forgecore_gpu_run` capability, `GpuExecutionPolicy`, `gpu_execution` tensor/quantization-geometry and actual-free-VRAM admission/auto layer selection, service GPU contract/admission/residency/unload diagnostics, JSON-lines `gpu_execution`, CLI `serve --gpu-expert-residency/--gpu-auto-layers`, and callback-scoped expert residency using bounded provider-owned async H2D transfer jobs completed/validated before registration/publication/binding; forgeCORE pin advances additively to `391c627ca38f6f36b7b7358f69924686a5809206` (`eee9ef2` MXFP4 dtype + provider demand upload API, `d826801` MXFP4 descriptor acceptance, `391c627` formatting; native unchanged). Hardware RTX 3050 target runs (two fresh standard `serve` processes, explicit/text greedy 2 tokens, context 64→effective 256, batch/ubatch 1, seq 1, threads 2, flash off, no N3 auth): auto placement selected 4/41 layers (37–39 + output; projected model 2,962,796,800 B, total device 3,626,217,728 B vs actual free 3,845,718,016 B; native observed GPU model/context/compute 2,962,793,344 + 5,326,848 + 2,044,032 B within admission); scheduler proof layer-37 `ffn_moe_argsort/topk/weights/up/down/weighted/out` and `MUL_MAT_ID` on CUDA0; generated `[1] → [1035,1032]` (`"# "`) and `café naïve — résumé` → `[1266,1035]` (`"\n\n#"`) identical across runs and matching CPU reference; 280 demand requests/280 successes, 100 experts, cache hits 50/misses 50, 200/200 provider async jobs (334,233,600 B), max pending 4/staging peak 6,684,672 B, 10 publication groups/0 failures, 200 native consumptions/`native_copied_bytes=0`, 20 bind groups/200 releases, zero outstanding/pending/active at end; GPU max used 3,182,428,160/3,155,165,184 B, min free 1,112,539,136/1,139,802,112 B, min host available 6.21/5.39 GB, peak anonymous 1.16 GB < 1.48 GB admitted host requirement; unload terminated/mappings observed 3→0/errors empty/model/session/tokenizer absent/no leftover process; artifact SHA/sizes/mtimes and native verifier unchanged. DeepSeek-Coder-V2-Lite same-path regression selected 8/28 layers (7 transformer + output), 1,890/1,890 provider jobs (3,779,297,280 B), 105 publication groups/0 failures, native consume 1,890/copied 0, outputs `[185,300]`/`[315,284]` (`" de l"` matches CPU; explicit-token second token differs due GPU quantized-kernel variation), clean unload. Provider CPU workspace **576/0/86**, Clippy/fmt clean; RAMforge CUDA-linked workspace **1,354/0/148**, check/clippy/diff clean. **No full-GPU/long-context/multi-sequence/continuous/speculative/CUDA paged-KV/non-greedy/sampling/inference-transfer overlap/performance/quality/production claim; manual validation NOT TESTED; general/unbounded `nemochonk` remains NotYet/fail-closed; FC-ASYNC-01–03 pipeline preserved.** Report: `docs/research/FC_ASYNC_05_GENERIC_GPU_MOE_EXECUTION_AND_EXPERT_RESIDENCY_2026-12-23/README.md`.
> **FC-ASYNC-06 host-resident MoE expert memory, native device cache and sustained CUDA NemoChonk inference (2026-12-23 — duplication removed, 4→13 layers, sustained deterministic inference; no full-GPU/overlap/performance/production claim):** on RAMforge baseline `bc17c91` (N3.2 preserved; FC-ASYNC-05; native `b13531` `517de4be...` + manifest `c6a3ac77...` 14/30 and CUDA digest `a64c20eb...` unchanged), code commit `91282316c84ce9a0ab0bc609a3ea62b14fae1e5e` adds generic host-resident routed-expert placement + native bounded MoE cache strategy (`GpuExpertResidencyStrategy::{HostResidentMoeCache,DeviceModelExternalResidency}`, default host-resident; `moe_cache_bytes` 256 MiB default, CPU share 0.0; geometry aligned routed bytes; admission removes routed bytes from GPU model projection and accounts cache as context; conservative one-token-top-k per routed layer cache floor; exact tensor-name pattern generation; post-load file-backed/not-CUDA expert residency verification; native pinned host-context/staging checks; CLI `--gpu-expert-strategy`/`--gpu-moe-cache-mib`); forgeCORE pin advances additively `391c627c..fce6ffce74214aef90be996d4854395aaf85ca02` exposing `ModelOptions::host_resident_tensor_patterns` and `ContextOptions::moe_cache_size`/`moe_cache_cpu_share` with no native change. Target RTX 3050 final guarded runs (fresh standard `serve`, context 64→256, batch/ubatch 1, seq 1, threads 2, F16 KV, flash off, no N3 auth): auto selected **13/41 layers** (layers 28–39 + output; 8 routed MoE layers `28,29,30,32,33,34,36,37`), **13,690,208,256 B** routed experts host/file-backed/not-CUDA verified (16/16 tensors), projected model 15,729,875,840 → **2,039,667,584 B**, native GPU model 2,039,657,344 + context 285,798,656 (incl. 255 MiB MoE cache) + compute 2,044,928 = **2,327,500,928 B** within 2,703,088,512 B admission vs free 3,845,718,016 B; host required 1,140,850,688 B (768 MiB runtime + 64 MiB reader staging + 256 MiB headroom); native observed host context 67,108,864 B (64 MiB direct-I/O reader), cache hits/misses target A 122/678, B 1,634/2,526 (8,051.62 MiB direct-I/O), C scheduler proof `CUDA0 model buffer 1945.17 MiB`, layers 28–40 CUDA0, all offloaded MoE `MUL_MAT_ID` nodes on CUDA0 reading `moe_cache.blk.*` banks; outputs CPU-reference parity `[1]→[1035,1032]` `"# "` / `café naïve — résumé`→`[1266,1035]` `"

#"`; sustained B explicit 8 tokens `# 2. Sınıf Hayat` repeated identical and text 16 tokens `

# Café naïve — résumé

## 1. Le café naïve` with 8-token repeat prefix identical; guard exit 0/no breach all runs, GPU max used 2,509,242,368 B (A/B/C), min free 1,785,724,928 B, peak anonymous 880.5/879.9/878.9 MB < 1.141 GB; unload terminated, mappings 4→0 (52,093,804,544→0 B), errors none, model/session/tokenizer absent, no leftover process; DeepSeek-Coder-V2-Lite 8/28 layers, 21/21 host tensors 2,687,500,288 B verified, GPU total **582,734,336 B** (from 3,011,993,728 B), cache 246.30 MiB, explicit/text quick outputs `[185,300]`/`[315,284]` and sustained 8-token deterministic repeats, clean unload (2→0); external-strategy regression 4/41 layers, 200/200 provider async jobs, 10 groups, native consume 200/copied 0, zero outstanding, clean unload. Validation: provider CPU workspace **578/0/86**, clippy 0 warnings/fmt clean; RAMforge CUDA-linked workspace **1,361/0/151** (48 suites), check/clippy exit 0 pre-existing warning classes, scoped rustfmt/diff clean; native verifier exit 0; artifact SHA/sizes/mtimes unchanged. Limits: no full-GPU/long-context/multi-sequence/sampling/non-greedy/continuous/speculative/paged-KV/inference-transfer overlap/performance/quality/production claim; manual validation **NOT TESTED**; general/unbounded `nemochonk` NotYet/fail-closed. Report: `docs/research/FC_ASYNC_06_HOST_RESIDENT_EXPERT_MEMORY_AND_SUSTAINED_INFERENCE_2026-12-23/README.md`.
> **FC-ASYNC-04 generic bounded CPU capability & first standard-path target inference (2026-12-23 — bounded `nemochonk` promoted only under attached bounded CPU contract; general/GPU still fail-closed):** on RAMforge `1f4e8db` (provider pin `666ffa94...`, native `b13531` `517de4be...` + manifest `c6a3ac77...` unchanged), code commit `03311edb1ffc49f879877363c82b979f9b0535a5` adds architecture-capability/metadata/policy-driven bounded CPU inference (`forgecore_bounded_cpu_run` split from general `forgecore_run`; `validate_bounded_cpu_inference_plan` uses descriptor validation, attached `BoundedCpuPolicy`, CPU-only/mmap-no-prefetch/no-repack/single-sequence/batch=1/ubatch=1/greedy/context-policy checks; no model-name/fingerprint gate in the generic path; N3 target-scoped experiment preserved), service capability/contract fields and JSON-lines `bounded_cpu`/unload-report exposure; CLI support/inspect/plan report bounded fields. Actual target through standard `ramforge serve --bounded-cpu` (context 64→effective 256, batch/ubatch 1, seq 1, threads 2, F16 KV, greedy, max 2 tokens, no N3 authorization): two fresh processes produced deterministic explicit `[1] → [1035,1032]` (`"# "`) and text `café naïve — résumé` (7 tokens) `→ [1266,1035]` (`"\n\n#"`); admission `admitted`/`unknowns=[]` (anonymous required 864,755,712 B), 1,048/1,048 host+file-backed (`53,363,567,164 B`), context 59,441,152 B/compute 2,095,840 B within admission, peak anonymous footprint 680,775,680/680,779,776 B (<90% guard 778,280,140), file-backed RSS peaks ~7.1/7.3 GB observed separately, unload `terminated`/mappings 2→0/errors empty, exit 0/no leftover process, artifact SHA/size/mtime and native verifier unchanged. Other-model `deepseek2` MoE bounded serve regression passed (exit 0, 7.84 s, deterministic `[185,185]`/`[315,284]`); `SmolLM2` missing explicit KV metadata failed closed at admission. Workspace **1,338 passed / 0 failed / 144 ignored**; check/clippy exit 0 pre-existing warning classes; `git diff --check` clean. **General/GPU/unbounded `nemochonk` remains NotYet/fail-closed; no CUDA/long-context/non-greedy/multi-sequence/continuous/speculative/quality/performance/production claim; FC-ASYNC-01–03 pipeline untouched/overlap NO-GO; manual validation NOT TESTED.** Report: `docs/research/FC_ASYNC_04_MOE_RUNTIME_READINESS_AND_FIRST_REAL_INFERENCE_2026-12-23/README.md`.

---

# 1. Project Vision and Engineering Principles

RAMforge is a local inference runtime focused on making large language models
usable under real memory, storage and hardware constraints. Its defining
direction is not merely "run a model", but:

- understand the model artifact, architecture and hardware;
- measure behavior instead of assuming it;
- plan execution around real host/device/storage limits;
- adapt selection to evidence, quality and workload;
- preserve correctness and resource safety under failure;
- explain what is planned, what was executed and what was observed;
- expand from inference into model engineering without losing runtime
  reliability.

## 1.1 Engineering principles

1. **Native truth over convenience.** forgeCORE and the pinned native substrate
   are authoritative for execution capabilities. RAMforge must not invent
   capabilities or bypass the abstraction boundary.
2. **Measure, then claim.** Analytical estimates, native allocations, observed
   residency and end-to-end performance are distinct evidence classes.
3. **Safety before sophistication.** Resource correctness, lifecycle integrity
   and failure isolation precede dynamic optimization.
4. **Quality is a gate, not a footnote.** Performance evidence from a
   quality-regressing configuration is not promotable.
5. **No hidden fallback.** Unsupported operations must fail explicitly or
   degrade through a documented, bounded path.
6. **Bounded systems.** Queues, caches, buffers, records and retries have
   explicit limits.
7. **Reproducibility.** Evidence records model, hardware, backend, context,
   settings, timestamps and provenance.
8. **One roadmap.** No parallel TODO lists or competing planning documents.
9. **No false dynamic movement.** Static placement, transfer primitives,
   advisory eviction and dynamic migration are different capabilities.
10. **Long-term maintainability.** Prefer explicit state machines, typed
    contracts, stable identities and versioned persistence.

## 1.2 Repository boundaries

- **forgeCORE** owns safe native abstractions, FFI/ABI boundaries, device and
  buffer primitives, staging/transfer primitives and native capability
  discovery.
- **RAMforge** owns orchestration, model/hardware intelligence, planning,
  scheduling, calibration, performance intelligence, quality validation,
  persistence, CLI and explainability.
- **Root forge** is the surrounding project repository and must not receive
  RAMforge code accidentally.
- **llama.cpp/ggml** remains the execution substrate through forgeCORE. RAMforge
  must not acquire direct llama.cpp or forge-sys dependencies.

---

# 2. Current Validated Project State

## 2.1 Milestone status

| Milestone | Status | Notes |
|---|---|---|
| R1 — Runtime architecture research | validated | Comparative runtime/native research |
| R2 — Performance intelligence | validated | Persistent evidence, prediction, confidence, planner |
| R3 / R3.1 — Onboarding and validation | validated | Model/hardware identity, scenarios, quality evidence |
| R4 — Unified memory and residency intelligence | validated | Memory snapshots, estimates, placement, transfers, MoE advisory |
| R5 — Adaptive execution | validated | Executable plans, preflight, authorization, apply/reconcile/promote |
| R6 / R6.1 — KV and context intelligence | validated | Formats, allocation, quality gates, unified/split KV, multi-prompt |
| R7 — Core scheduler stabilization | validated | Lifecycle, bounded batching, admission, independent stopping |
| R8 — Residency correction/stabilization | partially implemented | Supported/advisory scope corrected; native reclaim/migration absent |
| R9 — Oversized I/O | partially implemented | Legacy CPU out-of-core execution and evidence; ForgeCore streaming and VRAM paths blocked |
| R10 — Adaptive Runtime & Intelligent Resource Orchestration | partially implemented | R10.0–R10.18 complete: continuous execution, autonomous optimization/verification/rollback, crash recovery, supervisor drain/session replacement, unified runtime status, verified 5400 s soak and verified 7200 s supervised adaptive endurance campaign; R10 as a whole remains partial because exact continuation, shared native streaming/cancellation, multi-GPU/MoE and optional live telemetry (R10-H-51) remain open or blocked |
| R11.5 — Paged KV cache & context memory engine | implemented (host-side) | Bounded host paged KV manager integrated with `SharedMemoryBudget`; block tables, prefix sharing/COW/retention, eviction policies, rollback/cleanup and synthetic + real-model pressure evidence. Native attention integration, GPU/VRAM KV residency/transfer and long-context inference are not implemented; R11.4 identifier is occupied by the forgeCORE expert-boundary milestone |
| R11.6 — Native KV state cache & context checkpointing | implemented (host snapshot orchestration) | Bounded native serialized KV sequence-state cache over forgeCORE `seq_state_size`/`export_seq_state`/`import_seq_state`, integrated with `SharedMemoryBudget` (`kv:native_state:*`) and `InferenceService::generate`; real Qwen2.5-1.5B and DeepSeek-Coder-V2-Lite restore/equivalence/cleanup evidence. Native paged KV, GPU/VRAM KV transfer, dense weight streaming and dynamic streamed-expert binding remain blocked on forgeCORE public contracts; no native paged attention is claimed |
| R11.7 — Native streaming execution integration | implemented (real native lifecycle wiring) | Async R11.3 expert boundary installed in `InferenceService` real decode with actual-routing demand callbacks; optional static placement proves native consumption for selected slices; R11.6 native KV snapshot cache shares one `SharedMemoryBudget`; cooperative cancellation, injected-failure cleanup and DeepSeek-Coder-V2-Lite real evidence. Unbound live expert demand still falls back to native model storage; dynamic per-layer binding, dense weight handoff and native paged KV remain blocked on public forgeCORE contracts |
| R12.4 M1 — forgeCORE adoption & native CUDA paged-KV integration | implemented (narrow vertical slice) | Adopted reachable forgeCORE `c7d80731...`; fresh verified 11-patch native CPU/CUDA build; safe owner-thread `R12GpuRuntime` adapter, separate `DeviceMemoryBudget` VRAM ledger, `CudaPagedKvManager` unique-mutable-block policy and opt-in `InferenceService`/CLI `kv cuda-paged-bench` integration. Real Qwen2.5-1.5B Q4_0 F16 full-GPU behavioral/remapping/corruption/lifecycle evidence on RTX 3050; `tiny-qwen2moe` fixture lifecycle; cancellation/extension-failure/negative table/lease/cleanup tests. No GPU COW/prefix sharing, quantized KV, MLA/SWA/PLE, DeepSeek/Qwen2.5-7B GPU paged KV, async kernel cancellation, dense model streaming, quantized CUDA experts or performance claim. R12.2 dense remains standalone F32; R12.3 experts hardware-validated F32 tiny fixture only. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/` |
| R12.4 M2 — Paged-KV policy hardening & ownership coordination | implemented (documented scope) | Extended `CudaPagedKvManager` with free/reserved/mapped/pending-release pool states, unique mutable sequence ownership, table/generation validation, bounded free reuse (`max_free_blocks`), deterministic free-LRU eviction, rejection counters/reasons and owner-`view_count`-verified deferred release. Added bounded audited `DeviceMemoryBudget` transitions and separate-ledger `BudgetCoordinator` combined host/per-device snapshots; service status/diagnostics and multi-sequence begin/decode/finish/cancel/unload APIs; CLI `kv cuda-paged-m2`; explicit GPU COW copy rejection and contract note. Real Qwen2.5-1.5B Q4_0 F16 RTX 3050 evidence: two disjoint interleaved sequences match contiguous baseline tokens, freed blocks reused with assignment generations/counters while sibling stays mapped, LRU eviction, low-budget second-sequence rejection with surviving parity, deferred/lease/quiescence tests, separate host/device accounting and zero residue cleanup. M2 itself had no GPU COW/prefix sharing (later M3 adopts forgeCORE R14 copy/fork/COW), still no quantized KV, MLA/SWA/PLE, arbitrary-model GPU inference, async kernel cancellation, overlap or performance claim. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/results/qwen1_5b_cuda_paged_kv_m2.json` |
| R12.4 M3 + FC-PAGED-KV adoption — provider ownership, populated fork, transactional copy/COW | CPU validated (separated 16-patch CPU native tree; canonical native rebuild/CUDA deferred) | Adopted forgeCORE `10ed781afb45f712b7628a8b024ed6c9d2a79a70` (corrected B2 compile recovery on the `5e80585` FC-PAGED-KV-D08/B3 baseline; native `b13531` + 16-patch/30-file series): provider atomic populated fork (`CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION=1`) with placeholder/`Memory::copy_seq` workaround removed; B2 mutation-integrity guards/mirror coherence with RAMforge prechecks and explicit mirror sync observation; B3 atomic expert group bind/unbind (callback cleanup uses `unbind_expert_group` per tensor); D08 transactional copy/COW destination bytes with `FailedRolledBack` vs `FailedRetained`/`ProcessRestart` propagation, reports/service fail-closed retention. Retains R14 release completion, native D2D copy/fork/COW, budgeted spare allocation, admission/rollback and service diagnostics. **Pin adoption `3c8a75c` CPU validated**: check exit 0, Clippy 0 errors/190 warning lines, workspace 1,419/0/160, fixtures 3/8/1/1, N5/N4 JSON-lines 100/124, dependency contract 3/0, 16-patch CPU native verifier exit 0 on separated tree; canonical native tree still old 14-patch, CUDA/GPU/hardware validation deferred. Evidence: `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md`, `docs/research/FC_PAGED_KV_NATIVE_TRANSACTION_ADOPTION_2026-12-28/README.md`; prior 14-patch M3 evidence historical: `docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md` |
| R12.4 M3.1 — COW-aware paged-KV admission and budget planning | implemented (documented scope) | Added COW-aware decode admission planning over the existing manager snapshot: `GpuAdmissionCowBlock` metadata derived from live sequence logical mappings plus block ownership (`owners.len()>1`) and native immutable observations; deduplicated physical COW destination demand for planned continuation positions (logical-growth pages require no COW); separate `logical_blocks_required`/`logical_new_blocks`/`cow_blocks_required`/`planned_physical_new_blocks`/`planned_physical_blocks_total` plus reusable-free-block, pending-release and byte accounting; explicit `cow_spare_capacity_insufficient` rejection when COW spare demand is the specific shortfall (preserving existing pending/budget codes); read-only pure planning without new reservation/scheduler or native duplication. Manager/budget allocation boundary remains authoritative and revalidates changed capacity/COW demand. Deterministic CPU tests cover no-shared, one/multiple shared, position/metadata dedup, growth+COW sufficiency, COW-specific shortage, reusable/pending capacity, no-reservation/rollback, concurrent budget competition and non-COW preservation; real RTX 3050 M3 real suite 6/6 including COW-aware admission and allocation-boundary enforcement, `cuda_paged_kv_real` 13/13 with tiny fixture, CLI status 1/1, R11.6 3/3, R11.7 1/1, workspace 1255 passed/0 failed/115 ignored (serial and default parallel). No forgeCORE/root Forge changes, quantized KV, async COW scheduling or hardware fault injection claim; manual validation NOT TESTED. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md` |
| R12.4 M3.2 — Full-sequence GPU paged-KV COW execution and lifecycle (`M3.2-A..E`, `M3.2-V`) | implemented (documented scope) | Extended RAMforge integration over the existing R14 APIs without changing forgeCORE: explicit `unload_sequence`/`cuda_paged_kv_unload_sequence` with physical unique-block release, retained sibling ownership, pending-release drain and `sequences_unloaded_total`; finish-sequence drain failures now escalate instead of returning clean `Ok`; additive bounded diagnostics for per-sequence shared/private blocks, reply ownership counts and shared/private mapped pool counts. Stability IDs/acceptance: `M3.2-A` full-sequence multi-token/multi-chunk decode on committed shared prefix and forks with baseline/isolation validation; `M3.2-B` multiple forks, fork-of-mixed-fork, multi-block COW and ownership transitions; `M3.2-C` finish/cancel/unload/fork-destruction orders, failure cleanup and deferred-release lease/quiescence lifecycle; `M3.2-D` read-only COW-aware admission and authoritative budget reconciliation (multi-block COW and `cow_spare_capacity_insufficient`); `M3.2-E` shared/private ownership visibility in diagnostics/replies; `M3.2-V` preserved workspace/CUDA/R11.6/R11.7/CLI regressions. Real RTX 3050 Qwen2.5-1.5B Q4_0 F16 evidence: new `cuda_paged_kv_m32_real` 4/4 (full-sequence fork decode vs contiguous adaptive tolerance/top-10 + standalone paged `1e-3`; multi-fork lifecycle and repeated reuse/unload; multi-block COW admission/failure isolation; shared-fork deferred-release lease quiescence); M3 real 6/6, `cuda_paged_kv_real` 13/13 with tiny fixture, CLI status 1/1, R11.6 3/3, R11.7 1/1, workspace 1255 passed/0 failed/119 ignored serial and default parallel; check/clippy exit 0. No host-staged fallback, quantized KV, MLA/SWA/PLE, mixed placement, async/in-flight cancellation, hardware fault injection, broader model/hardware coverage or performance claim. Manual validation: NOT TESTED. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/M32_FULL_SEQUENCE_COW_LIFECYCLE.md` |
| R12.4 M3.3 — Multi-model GPU paged-KV compatibility & operational diagnostics (`M3.3-A..E`, `M3.3-V`) | implemented (documented scope) | RAMforge-owned compatibility/diagnostics correction over pinned R14 APIs without pin/forgeCORE changes: GGUF-authoritative architecture vs plan/model geometry mismatch rejection; loaded native metadata binding validation; value/array-aware detection of MLA (`kv_lora_rank`), SWA/pattern, PLE, soft-cap/ALiBi, heterogeneous layer geometry and explicit nonstandard K/V head metadata; structured `CudaPagedKvCompatibilityDiagnostic`/`Code` and read-only `CudaPagedKvCapacityAssessment`/`Code` on readiness report and CLI JSON/human output; clear session-open headroom configuration diagnostic with rollback. Stable criteria: `M3.3-A` meaningful distinct family matrix with explicit execution levels; `M3.3-B` additional supported family real GPU paged-KV fork/COW/lifecycle (`llama` SmolLM2-135M; `qwen2moe` fixture F32/F16/BF16) plus mandatory `qwen2` M3.2 baseline; `M3.3-C` corrections fail unsupported/stale/malformed config safely; `M3.3-D` bounded structured diagnostics preserve existing JSON/fields; `M3.3-E` unsupported, capacity, invalid-config, invalid-token/COW and low-budget/headroom failure boundaries; `M3.3-V` all regressions preserved. RTX 3050 evidence: M3.3 real 5/5; M3.2 real 4/4; M3 real 6/6; `cuda_paged_kv_real` 13/13; CLI status 2 normal + 1 ignored; R11.6 3/3; R11.7 1/1; workspace 1260 passed/0 failed/124 ignored serial & parallel; check/clippy exit 0. Qwen2.5-7B/32B metadata/config supported but capacity-insufficient on 4 GiB device (not loaded/executed); DeepSeek/GPT-NeoX/LFM3/Idol rejected metadata-only. Manual validation NOT TESTED. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/M33_MULTI_MODEL_COMPATIBILITY_DIAGNOSTICS.md` |
| R12.4 M3.4 — Real-model paged-KV dtype, block-geometry and operational boundary hardening (`M3.4-A..E`, `M3.4-V`) | implemented (documented scope) | Hardened pinned-R14 paged-KV surface without pin/forgeCORE changes: shared checked block-count helper with manager checked capacity-token arithmetic (overflow rejection instead of truncation/saturation); explicit manager K/V dtype equality rejection; live admission managed-geometry consistency validation and additive `block_tokens`/`block_bytes`/`context_per_sequence` fields; additive geometry-aware conservative `CudaPagedKvCapacityAssessment` fields (`capacity_information`, dtype, block bytes/tokens, context max, required blocks, effective-ledger blocks/fit), `CudaPagedKvCapacityInformation` and `vram_ledger_insufficient_for_context_geometry`; CLI JSON/human output retains existing fields. Real RTX 3050 execution matrix: Qwen2.5-1.5B (`qwen2`) and SmolLM2-135M (`llama`) F16/F32/BF16 full-sequence fork/COW/lifecycle plus preserved qwen2moe fixture F32/F16/BF16; SmolLM2 block_tokens 1/3/8 exact boundary/partial-final-block/context-limit/COW checks; exact/short/large-block budget and direct partial-allocation rollback/mismatch tests. Stable criteria: `M3.4-A` dtype execution/failure agreement; `M3.4-B` block/context/partial-block geometry and overflow safety; `M3.4-C` capacity/known-unknown/unavailable/recovery boundaries; `M3.4-D` bounded backward-compatible diagnostics; `M3.4-E` scope/ownership cleanup; `M3.4-V` M3.1–M3.3/workspace/CLI/R11.6/R11.7 preserved. Evidence: M3.4 real 4/4; M3.3 real 5/5; M3.2 real 4/4; M3 real 6/6; `cuda_paged_kv_real` 13/13; CLI 2 normal + 1 ignored; R11.6 3/3; R11.7 1/1; workspace 1263 passed/0 failed/128 ignored serial & parallel (37 suites); check/clippy exit 0. No quantized KV/MLA/SWA/PLE/mixed placement/async COW/cancellation/fault injection/performance claim; manual validation NOT TESTED. Evidence: `docs/research/R12_4_CUDA_PAGED_KV/M34_DTYPE_GEOMETRY_BOUNDARY_HARDENING.md` |
| NIGHT-DYNAMIC-EXPERT-2026-12-19 / R12.4 M4 — Dynamic Expert Execution Integration (pinned R11.8/R12.3 APIs) | implemented (documented scope) | Bounded campaign integration over pinned forgeCORE R14 `52dd15a...` without pin/forgeCORE/Studio/root changes: (A) RAMforge `dynamic_expert` bridge + `InferenceService` integration installs R11.8 callback-scoped CPU `StreamingExpertHandler` over existing `ExpertCacheManager`/`GgufDataSource`/`SharedMemoryBudget`; post-top-k demand loads/binds external host slices with no pre-decode static binding, charges/releases `streaming_expert:*` host bytes only after native unregister, rolls back post-bind failure/close, and exposes bounded RAMforge+native evidence. Real CPU validation: `tiny-qwen2moe` exact parity/4 windows/48 consumptions/copied 0/corrupt diff 1.82e-5/post-bind failure clean/budget 0; `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` exact parity/52 windows/1872 consumptions/copied 0/corrupt diff 10.232242/post-bind failure clean/budget used 284409856->0; `InferenceService` integration 10 windows/60 consumptions/copied 0/budget 0. (B) RAMforge `CudaExternalExpertManager` owns F32 tiny-fixture admission, separate per-device `DeviceMemoryBudget` reservations, owner-buffer metadata/upload through public GPU APIs, atomic group bind/replace/unbind policy, deferred release-completion polling, cleanup and bounded diagnostics; explicitly quiescent-boundary external group binding, not callback-scoped CUDA demand-time loading. RTX 3050 `tiny-qwen2moe` F32: 6 tensors/24 resources, GPU parity 0.0/CPU parity 9.61e-6, 15 consumed resources/30 native consumptions after overwrite, copied 0, overwrite diff 0.049745, replacement [0,1], release 12288->10240 bytes, cleanup complete budget 0/native live 0 destroyed 24. Evidence: workspace check/clippy exit 0; workspace tests 1263 passed/0 failed/132 ignored parallel and serial (39 top-level summaries); `dynamic_expert_real` 3/3; `cuda_external_experts_real` 1/1. Limitations: callback-scoped CUDA demand-time upload/binding, async SSD->RAM->VRAM overlap, quantized/F16/BF16 CUDA expert parity and model-storage fallback counters remain missing public contract recorded in RAMforge handoff issue #10 (forgeCORE proposed issue #2); pin unchanged; manual validation NOT TESTED. Evidence: `docs/research/NIGHT_DYNAMIC_EXPERT_2026-12-19/` |
| NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — callback-scoped CUDA expert demand streaming and native fallback evidence | implemented (documented F32 tiny-fixture scope) | Adopted verified public forgeCORE revision `55166f98327187c45be245c7b734e90555ab2192` (additive `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION=1` and `EXPERT_FALLBACK_CONTRACT_VERSION=1`, native patch 0013 / 13-patch 29-file series) after independent public API/source/test/evidence audit and rebuild of verified native toolchain `native-cuda-demand-55166f9`; initial T+30 audit at public `98dfd56`/pin `52dd15a` found no contract and is preserved in the audit matrix. Implemented RAMforge `cuda_dynamic_expert` `DynamicCudaExpertBridge` over existing `ExpertCacheManager`/`GgufDataSource`/host `SharedMemoryBudget` + separate `DeviceMemoryBudget`: actual post-top-k callback demand loads cache windows, reserves device budget before callback device allocation (via public handle), charges transient host staging during callback upload, verifies report/observation, commits device budget after native registration, atomically binds selected F32 routed experts per tensor with generation tracking, observes native consume/copy and fallback counters at release, explicitly unbinds/releases-with-completion and finalizes budget only after destruction/owner release; preserves existing quiescent R12.3 `CudaExternalExpertManager`; `InferenceService` integration plus safe adapter methods; F32-only metadata admission rejects other dtypes before budget/device work; bounded request/upload/bind/consume/fallback/failure/release diagnostics. Evidence on RTX 3050 `tiny-qwen2moe` F32: 12 real callback windows, 96 callback resources uploaded/bound, 78 native external consumptions, `copied_bytes=0`, GPU parity 0.0/0.0 and CPU parity 9.6075e-6/6.2045e-6, corrupt-upload logit diff 0.006360, full-binding fallback 0/0, partial-binding fallback 9 consumptions/4608 bytes with per-tensor arithmetic unchanged by subsequent full binding, post-bind failure/stale-generation/one-byte device-budget rejection rollback with zero native/device/host residue, device bytes 49152 reserved/released/outstanding 0, host staging 49152/49152/outstanding 0, host cache 8396288->0 after close, runtime owned/registered/inflight 0; service integration 10 windows/60 resources/60 native consumptions/copied 0/fallback 0/budgets 0. Preserved regressions on new pin: R11.8 CPU `dynamic_expert_real` 3/3, R12.3 quiescent `cuda_external_experts_real` 2/2; workspace check/clippy exit 0; workspace tests **1263 passed/0 failed/135 ignored** parallel and serial (40 top-level summaries); native `verify-applied`/`verify-series` 13 patches/29 files exit 0. Limitations: F32 tiny-qwen2moe only; no non-fixture real-model F32 callback, F16/BF16/quantized CUDA callback, async SSD->RAM->VRAM overlap, in-flight cancellation hardware test, dense/shared fallback, performance claim, hardware fault injection/device-loss; manual validation NOT TESTED. Evidence: `docs/research/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/` |
| REAL-MOE-CUDA-VALIDATION-2026-12-19 — real local MoE partial-offload CUDA callback execution | implemented (documented scope; real non-fixture DeepSeek Q4_K_M partial offload) | Inventoried 14 unique existing local model directories without downloads/copies/conversions/relocations; only two MoE families exist. Selected `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (`deepseek2`, 9.653 GiB, 27 layers/64 experts/6 used, MLA, 78 routed tensors 52 Q4_K/14 Q5_0/12 Q8_0); rejected `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` (`qwen4exp`, 74.586 GiB, 48 layers/512 experts/10 used, 144 routed tensors 96 IQ2_S/48 IQ4_NL; unsupported capability/dtypes + infeasible memory; metadata-only, not loaded/executed). After forgeCORE issue #4 audit confirmed native descriptor accepts DeepSeek dtype classes without API/pin change, implemented minimal RAMforge changes in `cuda_dynamic_expert.rs`: strict validated routed dtype admission (`F32`, `Q4_K`, `Q5_0`, `Q8_0`) with exact ggml row-size/byte-length validation and unit tests; placement-aware handler install that uploads/binds only GPU-resident MoE layers while CPU layers use native model-storage fallback; finite quantized corruption via zeroed blocks. Real RTX 3050 `gpu_layers=4` execution (`real_moe_cuda_execution` 1/1): 3 GPU transformer layers (24–26), 24 CPU layers (0–23); full-binding prompt+next decode 52 callback windows (46 CPU fallback + 6 GPU external), 141 resources/uploads/native consumptions, `copied_bytes=0`, upload bytes 296,468,480, device reserved/committed/released 296,468,480 peak 75,694,080, host staging reserved/released 296,468,480 peak 3,063,808, baseline vs callback max logit diff 0.0/0.0 with matching argmax; cache hits 8/misses 39/loaded 246,005,760; corrupt layer-24 upload diff 0.8230342864990234 with finite logits; fallback full binding GPU 0 vs CPU 414 consumptions/779,649,024 bytes (per-tensor arithmetic verified, 78 tensors/4992 experts); partial binding `max_experts_per_tensor=1` external +9, GPU fallback +78/164,003,840, CPU +801/1,503,608,832, parity 0.0; full recovery external +87, GPU fallback +0, CPU +801; injected post-bind failure/stale generation/1-byte device budget rollback zero residue; post-failure recovery parity 0.0 and 87 external consumptions; close host 313,114,624->0 (peak 316,178,432), device 0, native live/bound/copied 0/0/0 destroyed 141, runtime owned/registered/inflight/leases/bindings 0. Raw timings (no performance claim): baseline prompt/next 3392/527 ms vs callback 1531/624 ms with baseline first/cache warming. Limitations: validated dtypes only F32/Q4_K/Q5_0/Q8_0; partial offload only (no full DeepSeek GPU offload); no F16/BF16/other quant, IQ2/IQ4, `qwen4exp`, async overlap, in-flight cancellation hardware test, fault injection/device-loss, dense/shared fallback or performance claim; manual validation NOT TESTED. Evidence: `docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/` |
| R15 — GPU runtime operational reliability & orchestration | implemented (documented scope) | Added RAMforge operational state model (`uninitialized/initializing/ready/degraded/draining/cleaning_up/shutdown/failed`) with bounded transition/fault/recovery history; read-only forgeCORE device discovery and capability/readiness assessment separating discovery, initialization, execution usability and native R12.4 paged-KV probe/context support; typed admission/preflight with conservative pending-release/blocked-free/reusable-block/device-budget checks, reservation-boundary revalidation and counters; sequence-local isolation/consistency verification and Degraded/Failed admission blocking; deterministic staged cleanup/shutdown verification plus explicit recovery outcome tracking; ServiceStatus/diagnostics operational fields and read-only CLI `kv cuda-paged-status`. Preserved M1/M2, R11.6 and R11.7 behavior. Validated on current forgeCORE R14 pin `52dd15a...` with `native-r1211`: workspace serial 1249 passed/0 failed/109 ignored, 13/13 RTX 3050 GPU tests, CLI status ignored 1/1, R11.6 3/3, R11.7 1/1. R15 added no native device reset/context recovery/kernel cancellation or GPU COW itself, and no performance claim; M3 separately adopts the R14 ownership/copy/fork/COW APIs. Evidence: `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/` |

## 2.2 Current test and evidence baseline

At R8 correction close:

```text
cargo test --workspace
952 passed; 0 failed; 56 ignored
```

At R9 implementation:

```text
cargo test --workspace
963 passed; 0 failed; 59 ignored
```

At R10.0/R10.1 implementation:

```text
cargo test --workspace
1003 passed; 0 failed; 61 ignored
```

At R10.2/R9-C/R10.3 implementation:

```text
cargo test --workspace
1019 passed; 0 failed; 64 ignored
```

At R10.4 implementation:

```text
cargo test --workspace
1027 passed; 0 failed; 67 ignored
```

At R10.5 implementation:

```text
cargo test --workspace
1041 passed; 0 failed; 68 ignored
```

At R10.6 implementation:

```text
cargo test --workspace
1049 passed; 0 failed; 70 ignored
```

At R10.7 implementation:

```text
cargo test --workspace
1055 passed; 0 failed; 71 ignored
```

At R10.8 implementation:

```text
cargo test --workspace
1061 passed; 0 failed; 72 ignored
```

At R10.9 implementation:

```text
cargo test --workspace
1072 passed; 0 failed; 74 ignored
```

At R10.10 implementation:

```text
cargo test --workspace
1078 passed; 0 failed; 75 ignored
```

At R10.11 implementation:

```text
cargo test --workspace
1082 passed; 0 failed; 76 ignored
```

At R10.12 implementation:

```text
cargo test --workspace
1089 passed; 0 failed; 77 ignored
```

At R10.13 implementation:

```text
cargo test --workspace
1097 passed; 0 failed; 78 ignored
```

At R10.14 implementation:

```text
cargo test --workspace
1100 passed; 0 failed; 79 ignored
```

At R10.15 implementation:

```text
cargo test --workspace
1105 passed; 0 failed; 79 ignored
```

At R10.16 implementation:

```text
cargo test --workspace
1110 passed; 0 failed; 80 ignored
```

At R10.17 implementation:

```text
cargo test --workspace
1111 passed; 0 failed; 81 ignored
```

At R10.17-C4 implementation:

```text
cargo test --workspace
1111 passed; 0 failed; 82 ignored
```

At R10.17-C5 implementation:

```text
cargo test --workspace
1111 passed; 0 failed; 83 ignored
```

At R10.17-C6 implementation:

```text
cargo test --workspace
1111 passed; 0 failed; 83 ignored
```

At R10.17-C6B continuation:

```text
cargo test --workspace
1111 passed; 0 failed; 84 ignored
```

At R10.17-C6C continuation:

```text
cargo test --workspace
1113 passed; 0 failed; 86 ignored
```

At R10.17-C4 soak endurance follow-up:

```text
cargo test --workspace
1118 passed; 0 failed; 87 ignored
```

At R10.17 finalization audit:

```text
cargo test --workspace
1119 passed; 0 failed; 87 ignored
```

At R10.18 supervised adaptive endurance:

```text
cargo test --workspace
1121 passed; 0 failed; 88 ignored
```

R10.13 adds atomic adaptation bundles, operation-registry snapshots, robust
stage-cost estimation, durable streaming operations and restart-storm evidence.

R10.12 adds a durable operation registry, cost-normalized stage budgeting,
multi-parameter conflict arbitration and child-process fault coverage for
journal/manifest/lock/recovery transitions.

The 24 ignored `runtime_real` tests and the ignored `kv_sequences_real` test were
re-executed with the 1.5B model and passed. R10.11 adds compaction crash windows,
measured stage costs, deadline states, GEP-arbitrated recovery/streaming and a
23.41 s soak.

The 23 ignored `runtime_real` tests and the ignored `kv_sequences_real` test
were re-executed with the 1.5B model and passed. R10.10 adds multi-generation
snapshot crash tests, durable output provenance, weighted prefill accounting,
seeded random fault injection and a 22.78 s 256-request soak.

The 22 ignored `runtime_real` tests and the ignored `kv_sequences_real` test
were re-executed with the 1.5B model and passed. R10.9 adds process-kill fault
injection at persistence boundaries, authorized restart-from-beginning recovery
with idempotency identities, token-level weighted decode service and a 256-request
soak in addition to the R10.8 evidence.

The 20 ignored `runtime_real` tests and the ignored `kv_sequences_real` test
were re-executed with the 1.5B model and passed. R10.8 real evidence includes a
foreground supervisor executing a workload, interrupted recovery without replay,
corrupt/partial journal detection, GEP supervision admission and a 128-request
soak.

R7-relevant ignored tests were executed and passed. R8 real transfers were
executed on the local RTX 3050. R9 access/movement models, bounded coordination
and genuine legacy CPU out-of-core runs are validated; ForgeCore controlled
weight streaming and VRAM out-of-core execution remain blocked.

At R10 planning (2026-12-07), no code changed. The R9 1.5B out-of-core path was
independently re-executed: 512 MiB budget, 503.13 MiB managed peak, 3.61 GiB
logical/physical reads, exit 0. The R10 blueprint is in
`docs/research/R10_ARCHITECTURE_CONSOLIDATION/`. It defines 84 new child
objectives under R10.0 and R10-A..H/VAL, retains R10-001..008, and marks native
migration/interruption/multi-GPU/MoE execution honestly.

At R10.0/R10.1 implementation (2026-12-07), the evidence schema was corrected,
the bounded overlap pipeline was stabilized, canonical resource/capability/
proposal/autonomy contracts were added, and a shadow-only Global Execution
Planner with seven adapters, conflict detection, global feasibility,
deterministic arbitration, persistence and CLI was implemented. R9's 1.5B
out-of-core path was reproduced under schema 2. Real 1.5B/7B shadow plans and a
7B 512 MiB abstention are stored in
`docs/research/R10_ARCHITECTURE_CONSOLIDATION/results/`. No plan was applied and
no native operation was performed by the planner. See
`docs/handoff/R9_R10_2026-12-07.md`.

Current local evidence references:

- R5: `docs/research/R5_ADAPTIVE_EXECUTION/`
- R6/R6.1: `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/`,
  `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- R7: `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`,
  `docs/handoff/R7_CORRECTION_2026-12-06.md`
- R8: `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`,
  `docs/handoff/R8_CORRECTION_2026-12-06.md`
- R9: `docs/research/R9_OVERSIZED_MODEL_IO/`
- R10: `docs/research/R10_ARCHITECTURE_CONSOLIDATION/`

## 2.3 Validated capabilities (must not be overstated)

- Real multi-sequence batched prefill/decode through forgeCORE.
- Independent per-request sampling, EOS, stop tokens, max length and context.
- Partial-failure isolation and bounded scheduler admission.
- Host/VRAM analytical admission and reservation release.
- R6.1 KV allocation/quality evidence with exact scope.
- Unified and split KV modeling and native validation.
- Static layer/KV placement observation and host/device KV split.
- Pinned/pageable H2D/D2H transfer primitives with verification.
- Bounded read pipeline and physical/logical I/O distinction.
- Static staged-layer execution through the existing forgeCORE path.
- Iteration-level continuous batching with arrivals during decode, independent
  request sampling and native KV sequence release on the CPU/forgeCORE path.
- Persistent versioned evidence with corruption quarantine.

## 2.4 Explicit non-capabilities

- No dynamic weight, layer, KV or expert migration.
- No native eviction/reclaim guarantee.
- No arbitrary in-flight native interruption (continuous batching itself is
  implemented for the supported CPU/forgeCORE path).
- No production multi-request daemon.
- No controlled CPU out-of-core streaming through ForgeCore.
- No full oversized-model inference execution evidence.
- No multi-GPU residency validation.
- No executable MoE expert movement.
- No semantic equivalence claim from lexical token comparison.
- No backend evidence transfer between CPU/CUDA/Vulkan without compatibility.

---

# 3. Active Development Sequence

1. **R9 correction/stabilization** is implemented for the evidence contract,
   bounded coordination, movement scope and terminology. ForgeCore streaming
   and dynamic movement remain blocked; legacy CPU overlap is now validated.
2. **R10.0 foundations and R10.1 shadow planning** are implemented and
   validated for shadow planning. They do not authorize or apply runtime
   actions.
3. **R10.2 controller integration** is implemented for the legacy CPU path:
   shadow-plan validation, explicit confirmation, policy authorization, real
   RAMforge reservations, execution, observation, reconciliation, evaluation
   and release. ForgeCore/native execution authority remains unavailable.
4. **R9-C real overlap** is established for the legacy CPU layer engine:
   next-layer load/decode runs concurrently with current-layer compute under
   the same budget, with output equality and measured temporal overlap.
5. **R10.3 transition foundations** implement lifetime/ownership/peak/
   capability/quiescence/verification/recovery for managed releases; native
   weight/KV/expert migration remains blocked.
6. **R10.4 continuous execution** is implemented for the legacy CPU/forgeCORE
   context: a real iteration-level running set admits arrivals during decode,
   removes completed/cancelled sequences through native KV sequence removal,
   samples independently per request, bounds admission with the reservation
   ledger and adapts the prefill budget from measured cost. GEP feasibility and
   controller lifecycle are enforced at the session boundary. Native
   interruption after arbitrary in-flight work remains blocked.
7. **R10.5 predictive optimization** is implemented for a narrow bounded
   candidate axis: continuous workload identity, prediction-versus-observation
   comparison, quality-gated baseline/candidate experiments, persisted
   promotion and later use of the promoted config. A faster candidate was
   rejected for output regression. Versioned rollback was added in R10.6;
   per-event GEP re-arbitration remains unimplemented.
8. **R10.6 multi-dimensional optimization** is implemented for three typed
   parameters and pairwise interaction experiments, with conservative
   prediction correction, Pareto/hard-constraint decisions, versioned promotion,
   verified rollback, regression signals and cooldowns. Full multi-step search,
   automatic regression rollback and per-event GEP arbitration remain partial.
9. **R10.7 global orchestration** is implemented for first-class optimization
   proposals arbitrated by the GEP at experiment/promotion boundaries,
   priority-aware events/replans, workload-scoped promotions, chronological
   prediction validation and policy-controlled automatic recovery verified by
   observation. Per-iteration GEP arbitration, background recovery daemons and
   compatible-family workload reuse remain partial.
10. **R10.9 persistence and fairness hardening** adds cross-process single-writer
    journal ownership, snapshot-safe compaction, authorized idempotent
    restart-from-beginning recovery, token-level weighted decode service,
    evidence-gated workload compatibility, process-kill fault injection and a
    256-request soak. Multi-writer concurrency, exact continuation, validated
    family transfer, per-token GEP and multi-hour soak remain partial.
11. **R10.8 persistent supervision** is implemented as a foreground supervisor
    with a durable checksummed journal, conservative restart recovery, GEP
    workload-admission arbitration, weighted admission and operational CLI.
    Multi-writer durability, per-token GEP, token-level weighted fairness and
    compatible-family workload transfer remain partial.
12. **R10 implementation** proceeds by the dependency graph in section 7.
13. R10 remains runtime-only; Model Studio transformations are outside R10.
14. R7.x hardening may proceed in parallel where it does not depend on R8/R9
    native reconciliation.
15. R7.next dynamic scheduling is blocked by forgeCORE/native execution
    contracts and must not be represented as current functionality.

The sequence is dependency-driven, not merely numerical.

---

# 4. R7 — Core Runtime and Scheduler

## R7-CORE — Core Stabilization

- **Status:** validated
- **Priority:** P0
- **Phase:** R7
- **Description:** Explicit request lifecycle, validation/isolation, bounded
  queues, policies, analytical dual admission, reservations, independent
  sampling/stopping, real batched execution and partial-failure isolation.
- **Rationale:** Provides the request/batch substrate for all later runtime
  work.
- **Dependencies:** R5 execution lifecycle, R6.1 KV evidence.
- **Acceptance:** 945+ tests at R7 close; real CPU/CUDA multi-sequence runs;
  batched/sequential greedy equivalence; reservation release; invalid-request
  and deadline isolation.
- **Evidence:** `docs/handoff/R7_CORRECTION_2026-12-06.md`,
  `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`.
- **Blockers/limits:** synchronous bounded runner; no preemption, continuous
  batching or in-flight cancellation.
- **References:** R7 audit, stress and ignored-test documents.

## R7-HARDEN — Scheduler Hardening Phase

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Harden the validated scheduler for longer runs, weighted
  fairness, adaptive admission, reservation reconciliation and broader
  workload mixes.
- **Rationale:** R7 validation is bounded; long-running reliability and fairness
  need stronger evidence.
- **Dependencies:** R7-CORE; R8-FUT-01/02 for native accounting.
- **Acceptance:** aggregate acceptance defined by child objectives R7X-001..007.
- **Evidence required:** soak results, fairness traces, allocation-error
  distributions, failure-recovery tests.
- **Blockers/limits:** no production daemon scope.
- **References:** R7 stress report.

### R7X-001 — Long-duration scheduler soak testing

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Multi-hour bounded runs with repeated batches, arrivals,
  failures and persistence growth.
- **Rationale:** Current endurance is minutes, not a soak.
- **Dependencies:** R7-CORE.
- **Acceptance:** no leaked reservations/non-terminal records; bounded store
  and memory; stable latency percentiles over the defined run.
- **Evidence required:** time series, final store audit, failure counts.
- **Blockers/limits:** runtime cost; no native preemption.
- **References:** `STRESS_AND_ENDURANCE.md`.

### R7X-002 — Cost-aware weighted fair-share

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Weighted fairness accounting prompt/output cost, not only
  served count and priority.
- **Rationale:** Current fair-share is selection-level and approximate.
- **Dependencies:** R7-CORE.
- **Acceptance:** weighted share bounds and starvation bound under
  heterogeneous token budgets.
- **Evidence required:** policy comparison with per-request latency/fairness.
- **Blockers/limits:** fairness metric definition.
- **References:** R7 policy semantics.

### R7X-003 — Adaptive memory admission

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Update admission and headroom from observed allocations and
  prior allocation failures.
- **Rationale:** Analytical admission can over/underestimate native use.
- **Dependencies:** R7X-004, R8-FUT-01.
- **Acceptance:** no increase in allocation failures; no stale reservations;
  bounded overcommit policy.
- **Evidence required:** reconciliation error distribution and admission
  outcomes.
- **Blockers/limits:** hidden runtime buffers.
- **References:** R7 admission audit.

### R7X-004 — Reservation/actual reconciliation

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Compare per-request reservations with process/device memory
  at batch boundaries.
- **Rationale:** Reservations are analytical, not physical guarantees.
- **Dependencies:** R8-FUT-01/02.
- **Acceptance:** error distributions recorded per model/backend/placement;
  uncertainty visible.
- **Evidence required:** native observation reconciliation.
- **Blockers/limits:** native reporting granularity.
- **References:** R8 reconciliation audit.

### R7X-005 — Queue-wait and model-load accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Separate submission, model-load, queue, prefill and decode
  time in scheduler reporting.
- **Rationale:** Current queue wait includes model-load time in CLI runs.
- **Dependencies:** R7-CORE.
- **Acceptance:** phase timestamps reconcile; no double counting.
- **Evidence required:** timestamp trace and latency report.
- **Blockers/limits:** none technical.
- **References:** R7 CLI contract.

### R7X-006 — Workload-mix and contention benchmarks

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.x
- **Description:** Evaluate policy behavior under mixed prompt lengths, token
  budgets, priorities, deadlines and concurrent CPU/GPU pressure.
- **Rationale:** Current workload matrix is narrow.
- **Dependencies:** R7-CORE, R7X-002.
- **Acceptance:** per-policy comparison with medians/dispersion and tail
  latency.
- **Evidence required:** raw workload files and results.
- **Blockers/limits:** machine time.
- **References:** R7 stress report.

### R7X-007 — Concurrent failure and recovery accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R7.x
- **Description:** Exercise multi-request failure, cancellation, panic recovery
  and persistence failure without losing terminal state.
- **Rationale:** R7 covers isolated failures, not broad concurrent failure.
- **Dependencies:** R7-CORE, CORE-FUT-01.
- **Acceptance:** every request terminal, reservations released, no cross-request
  corruption.
- **Evidence required:** failure-injection traces.
- **Blockers/limits:** safe native failure injection.
- **References:** R7 failure report.

## R7-NEXT — Advanced Dynamic Scheduler Phase

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Continuous batching, dynamic sequence lifecycle and safe
  native interruption.
- **Rationale:** Needed for sustained arrival streams and lower tail latency.
- **Dependencies:** R7-CORE, R7-HARDEN, safe forgeCORE execution contract.
- **Acceptance:** child objectives R7N-001..008.
- **Evidence required:** dynamic batch traces and output identity.
- **Blockers/limits:** native substrate cannot safely mutate/interrupt an active
  decode at the pin.
- **References:** R7 limitations.

### R7N-001 — Continuous batching

- **Status:** blocked
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Admit/remove sequences during an active decode loop.
- **Rationale:** Improves utilization under arrivals.
- **Dependencies:** R7N-008, R7N-004.
- **Acceptance:** per-request output identity/isolation under joins/removals.
- **Evidence required:** real native dynamic batch test.
- **Blockers/limits:** no validated native mid-batch mutation contract.
- **References:** R7 next-phase scope.

### R7N-002 — Safe native interruption

- **Status:** blocked
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Cooperative/backend-supported cancellation during decode.
- **Rationale:** Current cancellation stops only before native execution.
- **Dependencies:** forgeCORE native capability.
- **Acceptance:** no corrupted KV/state; measured cancellation latency.
- **Evidence required:** native interruption experiment.
- **Blockers/limits:** synchronous native decode cannot be safely interrupted.
- **References:** R7 cancellation boundaries.

### R7N-003 — Dynamic arrivals

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Queue and admit requests arriving while a batch runs.
- **Rationale:** Current scheduler forms batches from an existing queue only.
- **Dependencies:** R7N-001.
- **Acceptance:** bounded latency/fairness under arrivals.
- **Evidence required:** arrival-stream benchmark.
- **Blockers/limits:** continuous batching.
- **References:** R7 architecture.

### R7N-004 — Independent sequence removal

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Remove completed/cancelled sequences without ending the batch.
- **Rationale:** Prevents completed work from wasting decode slots.
- **Dependencies:** R7N-001, KV sequence lifecycle.
- **Acceptance:** remaining outputs identical; KV release verified.
- **Evidence required:** native sequence surgery test.
- **Blockers/limits:** no validated active-decode sequence removal.
- **References:** R7/R6.1 sequence model.

### R7N-005 — Dynamic batch reconstruction

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Rebuild batch membership after completion, cancellation or
  priority change.
- **Rationale:** Static batch membership limits utilization.
- **Dependencies:** R7N-001/003/004.
- **Acceptance:** deterministic membership and no request duplication/loss.
- **Evidence required:** transition trace.
- **Blockers/limits:** native dynamic batching.
- **References:** scheduler hardening.

### R7N-006 — Scheduler-aware KV allocation/release

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Couple sequence admission/removal to KV allocation/free.
- **Rationale:** Prevents stale or overlapping KV ownership.
- **Dependencies:** R7N-004, R8 active-KV protection.
- **Acceptance:** KV accounting balances across dynamic lifecycle.
- **Evidence required:** native KV observation.
- **Blockers/limits:** no dynamic KV release contract.
- **References:** R6.1 KV model.

### R7N-007 — Dynamic sequence admission and context management

- **Status:** planned
- **Priority:** P2
- **Phase:** R7.next
- **Description:** Admit sequences with different remaining context and reserve
  capacity safely.
- **Rationale:** Static sequence count wastes context capacity.
- **Dependencies:** R7N-001, R7X-003.
- **Acceptance:** context exhaustion isolated; no overcommit.
- **Evidence required:** mixed-context dynamic workload.
- **Blockers/limits:** native dynamic context management.
- **References:** R6.1 context budgets.

### R7N-008 — Safe native execution-boundary contract

- **Status:** blocked
- **Priority:** P0
- **Phase:** R7.next
- **Description:** Define explicit forgeCORE/native contracts for mutation,
  interruption, synchronization and ownership at decode boundaries.
- **Rationale:** All advanced scheduler features depend on it.
- **Dependencies:** forgeCORE design and native evidence.
- **Acceptance:** documented API and tests for allowed operations.
- **Evidence required:** native source/runtime proof.
- **Blockers/limits:** pinned native substrate lacks the contract.
- **References:** forgeCORE boundary.

---

# 5. R8 — Residency, Transfers and Resource Planning

## R8-CORE — Adaptive Memory & Residency Scheduling

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Unified resource/tier model, capability contracts, residency
  planning, transition ledger, transfer measurements, persistence and R7
  integration.
- **Rationale:** Provides the memory-safety foundation for streaming and
  multi-device work.
- **Dependencies:** R4, R6.1, R7.
- **Acceptance:** R8-001..014 and R8-FUT objectives.
- **Evidence:** `docs/handoff/R8_CORRECTION_2026-12-06.md`,
  `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`.
- **Blockers/limits:** no native reclaim, dynamic migration, multi-GPU or
  end-to-end policy proof.
- **References:** R8 audit and roadmap entries.

### R8-001 — Unified resource model

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Weights, layers, tensors, KV, prefix, experts, scratch,
  staging and I/O buffers with identity, size, tier, state, activity and
  reconstructability.
- **Rationale:** Consistent accounting across planners.
- **Dependencies:** R4/R6.1.
- **Acceptance:** no double counting; active/pinned protection; tests.
- **Evidence:** residency unit tests, R8 audit.
- **Blockers/limits:** GGUF-name-derived resource graph.
- **References:** `runtime_intel::residency`.

### R8-002 — Dual host/VRAM budget enforcement

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Simultaneous host/VRAM constraints including KV, scratch,
  staging, headroom and concurrent requests.
- **Rationale:** Fitting one tier can exceed the other.
- **Dependencies:** R8-001, R7 admission.
- **Acceptance:** infeasible plans rejected; boundary/overflow tests.
- **Evidence:** planner feasibility, CLI budget tests.
- **Blockers/limits:** staging peak and native reconciliation.
- **References:** R8 dual-budget report.

### R8-003 — Capability contracts

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Static placement, KV creation placement, page release,
  staging, transfers, dynamic movement and prefix-state classification.
- **Rationale:** Prevent advisory features being executed.
- **Dependencies:** pinned native audit.
- **Acceptance:** capability matrix tests; unsupported transition rejection.
- **Evidence:** `CapabilityMatrix::pinned`, ledger tests.
- **Blockers/limits:** pinned native limitations.
- **References:** `residency.rs`.

### R8-004 — Residency planner objectives

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R8
- **Description:** Latency, throughput, memory, transfer, feasibility and
  balanced objectives with distinct heuristics.
- **Rationale:** Prior objectives were effectively identical.
- **Dependencies:** R8-001/002.
- **Acceptance:** objective-specific decisions and infeasibility reasons.
- **Evidence:** objective unit tests.
- **Blockers/limits:** no end-to-end policy performance proof.
- **References:** R8 dual-budget/eviction report.

### R8-005 — Eviction safety

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Only inactive, unpinned, reconstructable scratch/staging/
  I/O/prefix resources may be considered for eviction.
- **Rationale:** Unsafe eviction destroys active execution state.
- **Dependencies:** R8-001/003.
- **Acceptance:** active KV/weights/layers/experts/transfers/pinned protected.
- **Evidence:** eviction unit tests.
- **Blockers/limits:** no native reclaim proof.
- **References:** R8 eviction audit.

### R8-006 — Transition lifecycle

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Capability-aware begin/complete/fail/cancel with active,
  pinned and resident-state validation.
- **Rationale:** False residency is a safety defect.
- **Dependencies:** R8-003.
- **Acceptance:** invalid/duplicate/unsupported transitions rejected; failure
  recorded.
- **Evidence:** ledger tests and transfer CLI.
- **Blockers/limits:** ledger does not own native resources.
- **References:** `TransitionLedger`.

### R8-007 — Transfer and pinned-memory correctness

- **Status:** validated
- **Priority:** P0
- **Phase:** R8
- **Description:** Explicit H2D/D2H transfers with waits, byte verification,
  buffer lifetime safety and warmup.
- **Rationale:** Transfer correctness is prerequisite for any streaming.
- **Dependencies:** forge-staging.
- **Acceptance:** pinned/pageable, both directions, verified sizes; no early
  reuse.
- **Evidence:** 64 MiB × 3, 3 warmup; pinned 12.73 GB/s, pageable 8.94 GB/s.
- **Blockers/limits:** microbenchmark is not inference throughput.
- **References:** R8 transfer report.

### R8-008 — Native allocation reconciliation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R8
- **Description:** Compare planner/reservation estimates with native allocation
  observations.
- **Rationale:** Analytical plans can diverge from native reality.
- **Dependencies:** R8-002, R6.1 allocation evidence.
- **Acceptance:** error distributions for host/device and uncertainty recorded.
- **Evidence:** KV estimate vs native 0 bps on Qwen2.5-1.5B context 512 F16.
- **Blockers/limits:** full host/device reconciliation absent.
- **References:** R8 reconciliation evidence.

### R8-009 — R7 scheduler integration

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R8
- **Description:** Active KV protection, shared accounting and infeasible
  residency blocking batch admission.
- **Rationale:** Independent schedulers can make contradictory decisions.
- **Dependencies:** R7-CORE, R8-001/002.
- **Acceptance:** R7 regressions pass; no double count; active resources safe.
- **Evidence:** UnifiedPlanner infeasibility test; R7 suite.
- **Blockers/limits:** no shared per-request native reservation ledger.
- **References:** R8 integration report.

### R8-010 — MoE residency

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8
- **Description:** Expert load/unload and prefetch.
- **Rationale:** Potential working-set reduction for MoE models.
- **Dependencies:** native expert transfer API.
- **Acceptance:** verified expert bytes and routing correctness.
- **Evidence:** advisory metadata only (64 experts/6 used for DeepSeek-Coder-V2-Lite).
- **Blockers/limits:** pinned substrate has no expert movement API.
- **References:** `moe_residency_advice`.

### R8-011 — Dynamic weight/KV movement

- **Status:** rejected
- **Priority:** P2
- **Phase:** R8
- **Description:** Runtime relocation of weights or KV.
- **Rationale:** Would enable adaptive residency but requires safe native APIs.
- **Dependencies:** new native capability and ownership contract.
- **Acceptance:** safe move, synchronization, rollback and measured benefit.
- **Evidence:** none; no native API at pin.
- **Blockers/limits:** rejected under current substrate; rc-open only with new
  native evidence.
- **References:** R4/R8 capability audit.

### R8-012 — Multi-device residency

- **Status:** planned
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Multi-GPU placement, per-device budgets and transfers.
- **Rationale:** Current validation is single-GPU.
- **Dependencies:** R8-002/007/008, R8-FUT-05.
- **Acceptance:** per-device accounting and measured execution.
- **Evidence required:** real multi-GPU measurements.
- **Blockers/limits:** hardware/toolchain availability.
- **References:** hardware expansion.

### R8-013 — End-to-end residency impact

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Compare residency policies against resident/hybrid baselines.
- **Rationale:** Transfer speed is not inference improvement.
- **Dependencies:** R8-004/007/009, R8-FUT-04.
- **Acceptance:** TTFT, prefill, decode, total latency, memory and quality under
  identical workloads.
- **Evidence required:** real benchmarks with quality gates.
- **Blockers/limits:** no current end-to-end policy evidence.
- **References:** R8 benchmark roadmap.

### R8-014 — Residency persistence

- **Status:** validated
- **Priority:** P2
- **Phase:** R8
- **Description:** Bounded plan/run evidence with schema and corruption
  quarantine.
- **Rationale:** Reproducibility and provenance.
- **Dependencies:** R2 store.
- **Acceptance:** plan/transfer records round-trip; legacy stores load.
- **Evidence:** runtime registry tests, plan persistence.
- **Blockers/limits:** history is not current residency.
- **References:** `runtime.residency_plans`.

## R8 Future Objectives

### R8-FUT-01 — Complete Memory Reconciliation

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Reconcile predicted host/VRAM use with actual native
  allocations and runtime observations, including phase-specific peaks.
- **Rationale:** Analytical estimates cannot guarantee physical safety.
- **Dependencies:** R8-008, R7X-004.
- **Acceptance:** error bounds across models, contexts, backends and placement;
  uncertainty surfaced in plans.
- **Evidence required:** native snapshots vs predictions.
- **Blockers/limits:** reporting granularity and hidden buffers.
- **References:** R8-008.

### R8-FUT-02 — Staging Memory Accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Account for pinned memory, staging buffers, temporary
  transfer buffers, source+destination coexistence and transition peaks.
- **Rationale:** Transfers can transiently exceed steady-state budgets.
- **Dependencies:** R8-007, R8-FUT-01.
- **Acceptance:** admission/budget includes transition peak without double
  counting.
- **Evidence required:** measured peak staging memory during transfer.
- **Blockers/limits:** native buffer visibility.
- **References:** R8 transfer audit.

### R8-FUT-03 — Native Eviction and Reclamation

- **Status:** blocked
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** Prove supported eviction operations actually release native
  resources and make capacity available.
- **Rationale:** Advisory eviction is not reclamation.
- **Dependencies:** native release API and observability.
- **Acceptance:** before/after native allocation evidence; failed/partial/delayed
  reclaim tracked.
- **Evidence required:** native reclaim experiment.
- **Blockers/limits:** no safe native reclamation contract at pin.
- **References:** R8-005.

### R8-FUT-04 — Residency Strategy Benchmarking

- **Status:** planned
- **Priority:** P1
- **Phase:** R8-FUT
- **Description:** End-to-end comparison of residency strategies.
- **Rationale:** Planner choices must prove user-visible benefit.
- **Dependencies:** R8-013, R9-E.
- **Acceptance:** TTFT, prefill, decode, total latency, transfer overhead,
  memory pressure and quality measured under identical workloads.
- **Evidence required:** repeated baselines and policy runs.
- **Blockers/limits:** test time and stable workloads.
- **References:** R8-013.

### R8-FUT-05 — Multi-GPU Residency

- **Status:** planned
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Per-device capacity, topology, bandwidth, transfer cost and
  placement.
- **Rationale:** Single-GPU planning cannot generalize.
- **Dependencies:** R8-012, HW-001.
- **Acceptance:** real multi-GPU execution and accounting.
- **Evidence required:** multi-device benchmark.
- **Blockers/limits:** hardware availability.
- **References:** R8-012.

### R8-FUT-06 — Executable MoE Residency

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Move from advisory expert working set to real expert-aware
  loading/unloading.
- **Rationale:** MoE working sets can dominate model size.
- **Dependencies:** native expert visibility/transfer, real routing evidence.
- **Acceptance:** verified expert bytes/load/unload and quality preservation.
- **Evidence required:** real MoE execution, not synthetic routing.
- **Blockers/limits:** no native expert movement API.
- **References:** R8-010.

### R8-FUT-07 — Dynamic Resource Migration

- **Status:** blocked
- **Priority:** P2
- **Phase:** R8-FUT
- **Description:** Safe runtime movement of weights, layers, KV blocks or
  experts between tiers.
- **Rationale:** Long-term adaptive residency.
- **Dependencies:** new native capabilities, ownership, synchronization,
  rollback and performance validation.
- **Acceptance:** demonstrably safe and beneficial migration.
- **Evidence required:** native capability proof and end-to-end benchmark.
- **Blockers/limits:** substrate lacks safe migration; do not simulate.
- **References:** R8-011.

---

# 6. R9 — Controlled Streaming and Genuine Out-of-Core Execution

R9 is the active milestone. The legacy CPU engine has genuine out-of-core
evidence; ForgeCore still provides mmap/demand-paged loading rather than
controlled weight streaming, so no ForgeCore out-of-core claim is made.

## R9-A — Controlled Model Streaming

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Distinguish mmap, ordinary reads, page cache, prefetch and
  controlled streaming; implement bounded, observable reads.
- **Rationale:** Current primitives are not a streaming runtime.
- **Dependencies:** R8-FUT-01/02.
- **Acceptance:** know what/when/how much is read; measured bandwidth/read
  amplification/page faults where possible; cancellation/errors handled.
- **Evidence required:** controlled cold/warm I/O traces and stream execution.
- **Evidence:** R9 access-mechanism taxonomy, scoped movement matrix, legacy
  CPU layer-streaming plan and evidence records, bounded read/consume pipeline
  with cancellation, consumer/reader failure and injected failure, and warm/cold
  read traces in `docs/research/R9_OVERSIZED_MODEL_IO`.
- **Implementation evidence:** evidence schema 2 rejects contradictory
  out-of-core claims; `r9_evidence_15b_512m_schema2.json` is a real run;
  movement rows carry scope/evidence class; overlap reports enforce buffer
  bounds. See `docs/handoff/R9_R10_2026-12-07.md`.
- **Blockers/limits:** no controlled CPU/GPU weight streaming through
  ForgeCore; the legacy CPU engine is the only validated controlled path;
  model reads are profiled but cannot be cancelled mid-layer.
- **References:** R9 README, I/O primitives.

## R9-B — Out-of-Core Inference

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Run real inference when working set exceeds RAM/VRAM.
- **Rationale:** The core R9 objective.
- **Dependencies:** R9-A, R9-C, R9-D.
- **Acceptance:** real model execution, resource accounting, failure handling,
  baseline comparison and quality validation.
- **Evidence required:** end-to-end oversized-model run.
- **Evidence:** Qwen2.5-7B Q4_K_M (4,677,120,000 bytes) executed under a 2 GiB
  managed budget with 1.99 GiB managed peak, and produced output identical to
  the 6 GiB resident run. A 1.5B model executed under 512 MiB. Raw records in
  `docs/research/R9_OVERSIZED_MODEL_IO/results`.
- **Blockers/limits:** valid only in the legacy CPU engine and only beyond host
  RAM; no VRAM out-of-core execution; repeated per-token layer reads make it
  slow; 32B model planned but not executed.
- **References:** R9-002.

## R9-C — I/O and Execution Coordination

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Coordinate reads, staging, pinned memory, H2D, compute,
  layer/tensor consumption, prefetch and release.
- **Rationale:** Asynchronous APIs do not prove overlap.
- **Dependencies:** R8-007, R9-A.
- **Acceptance:** measured overlap, buffer ownership, backpressure and failure
  recovery.
- **Evidence required:** serial vs pipelined comparison.
- **Evidence:** `ramforge io overlap` measures synthetic serial/pipelined
  read/consume coordination; it is retained only as a coordination benchmark.
  `ramforge io overlap-model` now runs the same real token through the serial
  and overlapped streaming forwards (`forward_single_streaming` versus
  `forward_single_streaming_overlapped`), requires hidden-state equality and
  reports per-layer load/compute interval intersection. On the 1.5B q4 model
  under 512 MiB: 27 prefetched layers, 27/27 intersected windows, 748.4 ms
  measured overlap, 98.75% temporal overlap, identical hidden state and 20.6%
  lower wall time than the serial streaming path.
- **Implementation evidence:** `streaming_overlap.rs`, the overlapped forward
  in `streaming_model.rs`, and `io overlap-model`; real ignored test
  `overlap_model_proves_real_compute_read_overlap`. See
  `docs/handoff/R10_EXECUTION_2026-12-07.md`.
- **Blockers/limits:** the overlapping path is legacy CPU only, holds two
  layer representations, bypasses the decoded-layer LRU cache and does not yet
  carry a cancellation token; ForgeCore/GPU transfer/compute overlap remains
  unsupported.
- **References:** R9 staged-layer evidence.

## R9-D — Dynamic Residency Foundations

- **Status:** blocked
- **Priority:** P1
- **Phase:** R9
- **Description:** Determine which resources can safely move at runtime.
- **Rationale:** Avoid inventing dynamic movement.
- **Dependencies:** R8-FUT-07, forgeCORE capability.
- **Acceptance:** per-resource native operation, synchronization, rollback and
  measured benefit.
- **Evidence required:** native capability proof.
- **Evidence:** per-resource movement matrix records which directions are
  validated, static-only, advisory, unsupported or require context
  reconstruction at the pin.
- **Blockers/limits:** no safe weight/KV/expert migration at pin.
- **References:** R8-011.

## R9-E — End-to-End Validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9
- **Description:** Validate storage→RAM→VRAM→execution with throughput, latency,
  quality, memory/transfer peaks and failure recovery.
- **Rationale:** A useful out-of-core runtime, not primitives.
- **Dependencies:** R9-A/B/C/D, QUAL objectives.
- **Acceptance:** full pipeline evidence and comparison against best existing
  baseline.
- **Evidence required:** raw end-to-end results.
- **Evidence:** storage→RAM→CPU execution validated for 7B under 2 GiB with
  quality equality against a resident baseline, managed/RSS peaks and
  logical/physical read counts. Failure and cancellation are tested in the
  coordination pipeline, not in mid-model execution.
- **Blockers/limits:** no storage→VRAM→execution pipeline; R9-C overlap is
  legacy-CPU-only; R9-D dynamic movement blocked.
- **References:** R9 final report.

## R9 Legacy Work-Item Registry

These IDs are retained for continuity and are subordinate to R9-A..E.

### R9-001 — Controlled CPU out-of-core streaming through ForgeCore

- **Status:** blocked
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Controlled CPU layer/data streaming through ForgeCore.
- **Rationale:** Required for true out-of-core inference.
- **Dependencies:** R8-FUT-01/02, R9-A.
- **Acceptance:** bounded observable streaming with recovery.
- **Evidence required:** native streaming path.
- **Blockers/limits:** no safe path at pin.
- **References:** R9-A/R9-D.

### R9-002 — Full oversized model execution

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Real inference beyond RAM/VRAM.
- **Rationale:** R9 goal.
- **Dependencies:** R9-A/B/C/D.
- **Acceptance:** end-to-end oversized run.
- **Evidence required:** real measurement.
- **Evidence:** legacy CPU 7B execution under a 2 GiB managed budget; 1.5B
  execution under 512 MiB.
- **Blockers/limits:** host-RAM overcommit only; no VRAM out-of-core run.
- **References:** R9-B.

### R9-003 — Read/compute overlap validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** Prove actual I/O/compute overlap.
- **Rationale:** Async APIs are not proof.
- **Dependencies:** R9-C.
- **Acceptance:** serial vs pipelined comparison.
- **Evidence required:** pipeline trace.
- **Evidence:** serial vs bounded pipelined read/consume runs with buffer
  counts, in-flight peaks, cancellation and injected failure.
- **Blockers/limits:** consumer is synthetic; no model-compute overlap.
- **References:** R9-C.

### R9-004 — Dual host+VRAM I/O planning

- **Status:** planned
- **Priority:** P1
- **Phase:** R9 legacy
- **Description:** I/O planning under simultaneous host/VRAM budgets.
- **Rationale:** Staging can transiently overcommit.
- **Dependencies:** R8-FUT-02.
- **Acceptance:** feasible plan with transition peaks.
- **Evidence required:** budget tests.
- **Blockers/limits:** staging accounting.
- **References:** R9-A/R9-E.

### R9-005 — Cache eviction/control experiments

- **Status:** deferred
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Controlled page-cache experiments.
- **Rationale:** Understand cache effects.
- **Dependencies:** R9-A.
- **Acceptance:** reproducible warm/cold methodology.
- **Evidence required:** experiment.
- **Blockers/limits:** no destructive cache control.
- **References:** R9-A.

### R9-006 — Expert I/O

- **Status:** blocked
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Expert-level storage/transfer.
- **Rationale:** MoE out-of-core.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real expert I/O evidence.
- **Evidence required:** MoE execution.
- **Blockers/limits:** no expert API.
- **References:** R8-FUT-06.

### R9-007 — Vulkan I/O validation

- **Status:** planned
- **Priority:** P2
- **Phase:** R9 legacy
- **Description:** Validate I/O/placement on Vulkan.
- **Rationale:** Backend coverage.
- **Dependencies:** HW-004.
- **Acceptance:** real Vulkan measurement.
- **Evidence required:** backend tests.
- **Blockers/limits:** toolchain.
- **References:** R9-C/HW-004.

---

# 7. R10 — Adaptive Runtime & Intelligent Resource Orchestration

R10 is the next runtime milestone after the R9 correction/stabilization pass.
The architecture and roadmap in this section were consolidated on 2026-12-07
from the actual R2–R9 code, the forgeCORE/native boundary and primary external
research. R10.0 contracts, the R10.1 shadow planner, the R10.2 legacy-CPU
execution controller, the R10.4 continuous execution path, the R10.5
prediction/optimization loop, the R10.6 multi-dimensional/reversible optimizer,
the R10.7 GEP-arbitrated orchestration/recovery path and the R10.8 persistent
supervisor/durable journal are implemented.
Real R9-C read/compute overlap is validated for the legacy CPU layer engine, and
R10.3 transition foundations are implemented for managed releases. Continuous
batching admits arrivals during decode, removes terminal sequences through
native KV sequence operations, and adapts the prefill budget from measured cost.
Dynamic weight/KV/expert migration, heterogeneous execution and arbitrary native
interruption remain blocked.

R10 uses a **hybrid** architecture: specialized planners retain domain
ownership; a central Global Execution Planner composes, validates, arbitrates
and explains one plan; an Execution Controller owns authorization-to-
reconciliation; a controlled autonomy policy decides what may happen
automatically. R10 is runtime-only and does not include training, pruning,
abliteration, distillation, merging or model transformation.

The supporting dossier is
`docs/research/R10_ARCHITECTURE_CONSOLIDATION/`. The ten validation gates are
defined in `VALIDATION_STRATEGY.md`; no gate has passed.

## 7.0 R10 foundations

### R10-FND-01 — Global resource identity and ownership model

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Define one stable `ResourceId` and ownership model for
  weights, layers, tensors, KV sequences/blocks, experts, prefix state,
  staging, pinned, I/O, scratch and workspace resources. Preserve domain
  identities through explicit adapters.
- **Rationale:** R4/R8/R9 currently use different resource, tier and state
  models; plans cannot be safely composed without one identity.
- **Scope:** identity, ownership, lifetime mapping, reference counting and
  adapters. Out: replacing domain-specific planners or native handles.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R8-001, R8-003, R9-D.
- **Acceptance:** every budgeted resource maps to one ID and one owner; no
  double counting on 1.5B/7B fixtures; active/pinned/shared states are explicit.
- **Evidence required:** adapter tests and resource graph snapshots.
- **Implementation evidence:** `resource_model.rs` canonical IDs/domains/lifetime/reservations; CLI adapters for real 1.5B/7B shadow snapshots; legacy representations still exist.
- **Blockers/limits:** GGUF-name-derived identity; hidden native buffers.
- **References:** R10 `RESOURCE_MODEL.md`, `CURRENT_STATE_AUDIT.md`.

### R10-FND-02 — Global reservation ledger and transition peaks

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Add transactional reservations per action/resource with
  requested, granted, applied, committed and released states. Admission uses
  transition peaks including source/destination coexistence.
- **Rationale:** Existing ledgers are advisory and do not prevent cross-planner
  overcommit.
- **Scope:** host/VRAM/storage/pinned/queue reservations and release ordering.
  Out: native allocator replacement.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-FND-01, R8-FUT-02, R7X-004.
- **Acceptance:** reserve-before-apply; reverse-order release on failure; no
  leaked reservation after cancellation; transition peak never undercounted.
- **Evidence required:** failure-injection traces and native reconciliation.
- **Implementation evidence:** `aggregate_requirements`/`check_capacity` per domain; `ShadowReservation` distinct from real `Reservation`; no runtime apply path.
- **Blockers/limits:** native reporting granularity; hidden buffers.
- **References:** R10 `RESOURCE_MODEL.md`.

### R10-FND-03 — Unified capability contract registry

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Unify architecture/quantization support, device capabilities,
  residency operations and movement directions into one operation-oriented
  capability registry with `supported`, `unsupported`, `unknown` and evidence
  requirements.
- **Rationale:** `support.rs`, `execution.rs`, `CapabilityMatrix` and
  `MovementSupport` can disagree; unknown must not become executable.
- **Scope:** capability queries and evidence binding. Out: inventing native
  capabilities.
- **Ownership:** RAMforge runtime with forgeCORE inputs.
- **Dependencies:** R8-003, R9-D, CORE-FUT-03.
- **Acceptance:** every executable action resolves to one capability record;
  unknown/unsupported actions are refused with exact reasons.
- **Evidence required:** contract tests and a capability matrix snapshot.
- **Implementation evidence:** `CapabilityRegistry::from_existing` derives scoped contracts from R8/R9; legacy-vs-ForgeCore tests prevent capability upgrade.
- **Blockers/limits:** incomplete native observability.
- **References:** R10 `CURRENT_STATE_AUDIT.md`, `SUBSYSTEM_CONTRACTS.md`.

### R10-FND-04 — Planner contract and proposal schema

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Define the versioned specialized-planner interface:
  proposals, constraints, confidence, evidence, advisory/executable status,
  supported/unsupported operations and reservation requests.
- **Rationale:** A global planner cannot arbitrate opaque outputs.
- **Scope:** contracts and validation. Out: merging all planners into one.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-FND-01/03.
- **Acceptance:** every planner proposal validates; malformed/unknown fields
  fail closed; advisory proposals cannot execute.
- **Evidence required:** schema round-trip and negative tests.
- **Implementation evidence:** `proposal.rs` contract is consumed by seven shadow adapters; malformed/duplicate actions reject.
- **Blockers/limits:** none technical.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`,
  `SUBSYSTEM_CONTRACTS.md`.

### R10-FND-05 — Execution-scoped evidence and provenance

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Bind measurements and decisions to execution, plan, action,
  model, hardware, backend, placement, context and policy identities; separate
  requested/reserved/native-accepted/observed values.
- **Rationale:** Existing evidence is domain-scoped; decisions cannot be
  audited end to end.
- **Scope:** provenance schema and bounded retention. Out: unbounded telemetry.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R2 performance identity, R10-FND-02.
- **Acceptance:** every action has an evidence chain; stale/incompatible
  evidence cannot authorize; corrupt stores quarantine.
- **Evidence required:** provenance round-trip and invalidation tests.
- **Implementation evidence:** `OutOfCoreEvidence` schema 2 and `ObservationIdentity`; real schema-2 1.5B run in results.
- **Blockers/limits:** missing native fields.
- **References:** R10 `TARGET_ARCHITECTURE.md`.

### R10-FND-06 — Global constraint and objective model

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Define hard/soft constraints and normalized objectives for
  safety, quality, deadlines/fairness, latency, throughput, memory, transfer
  and cost, with deterministic arbitration.
- **Rationale:** Subsystem objectives use different units and priorities.
- **Scope:** constraint and scoring model. Out: a generic optimizer.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-FND-04, R7X-002, PERF-FUT-08.
- **Acceptance:** hard failures cannot be hidden in scores; equal inputs give
  equal plans; every objective has a unit and normalization.
- **Evidence required:** scoring/tie-break fixtures and explanation snapshots.
- **Implementation evidence:** Deterministic comparator and hard/soft separation exercised by conflict, quality and prediction tests.
- **Blockers/limits:** objective weights require user policy.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-FND-07 — Controlled autonomy policy schema

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Add an immutable, versioned policy covering budgets,
  concurrency/queue, allowed/forbidden actions, quality/confidence thresholds,
  experiment limits, authorization, rollback, cooldowns and audit retention.
- **Rationale:** Existing R5 policy is a four-mode boolean authorization.
- **Scope:** policy schema, validation and classification lookup. Out:
  automatic permission expansion.
- **Ownership:** RAMforge runtime and CLI.
- **Dependencies:** R10-FND-03/06.
- **Acceptance:** derived policy can only be stricter; every C action requires
  scoped confirmation; no silent budget expansion.
- **Evidence required:** policy escalation and audit tests.
- **Implementation evidence:** `AutonomyPolicy` with A/B/C/D, strict/confidence fields and `derive_stricter`; plan carries policy id/version.
- **Blockers/limits:** user-facing defaults need review.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-FND-08 — Execution controller lifecycle extension

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.0
- **Description:** Extend the R5 lifecycle with validate, authorize, preflight,
  reserve, apply, observe, reconcile, evaluate, adapt, promote/reject/rollback
  and explicit partial-failure semantics.
- **Rationale:** R5 lacks rollback, has unused declared states and no
  reservation/observation coupling.
- **Scope:** lifecycle and action records. Out: replacing native execution.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-FND-02/05, R5 lifecycle.
- **Acceptance:** idempotent apply; reservation release on failure; no success
  without observation for B/C actions; rollback is a new audited action.
- **Evidence required:** lifecycle/failure-injection tests.
- **Implementation evidence:** `runtime_intel::controller::ExecutionController`
  implements received→validated→authorized→reserved→prepared→executing→
  observed→reconciled→evaluated→completed plus rejected/failed/cancelled/
  unsupported/recovery-required states. Reservations are released on failure;
  terminal transitions are immutable; `orchestrate execute` requires
  `--confirm` and re-supplies the workload at execution time.
- **Blockers/limits:** legacy CPU is the only executable action; native
  allocation acceptance and native abort/async contracts remain unavailable.
- **References:** R10 `SUBSYSTEM_CONTRACTS.md`, `CONTROLLED_AUTONOMY.md`.

## R10-H — Unified Global Execution Orchestration

### R10-H-01 — Workload descriptor and normalization

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Normalize model, request mix, context/output sizes,
  concurrency/arrivals, objectives, quality policy, budgets and environment
  into one immutable planning input.
- **Rationale:** Planning currently receives caller-built fragments.
- **Scope:** descriptor and validation. Out: model download/transformation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R2/R3 identities, R10-FND-01/05.
- **Acceptance:** all planners consume one descriptor; missing fields are
  explicit unknowns; incompatible identities fail before planning.
- **Evidence required:** descriptor fixtures for 1.5B/7B and CPU/CUDA.
- **Implementation evidence:** `WorkloadDescriptor` built from real GGUF/hardware facts for 1.5B and 7B shadow runs.
- **Blockers/limits:** metadata gaps.
- **References:** R10 `TARGET_ARCHITECTURE.md`.

### R10-H-02 — Specialized proposal aggregation

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Collect bounded proposals from scheduler, residency, I/O,
  KV, hardware/placement, quality/policy and prediction planners.
- **Rationale:** No current component aggregates more than a fixed sequence.
- **Scope:** aggregation, timeouts, abstention and proposal caps. Out:
  replacing domain planners.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-FND-04, H-01.
- **Acceptance:** every proposal has evidence/confidence/authority; planner
  errors do not crash planning; caps enforced.
- **Evidence required:** aggregation and timeout tests.
- **Implementation evidence:** Seven default adapters; proposal/candidate/time bounds enforced with diagnostics.
- **Blockers/limits:** none technical.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-03 — Conflict detection

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Detect resource double-claims, tier incompatibility, budget
  sums, ordering cycles, capability/quality/policy conflicts and stale evidence.
- **Rationale:** Individually feasible plans can be jointly unsafe.
- **Scope:** conflict classes and explanations. Out: silent plan mutation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-02, FND-02/06.
- **Acceptance:** every conflict is reported with the participating proposals;
  no conflict is averaged away.
- **Evidence required:** conflict fixture suite.
- **Implementation evidence:** Resource double-claim, exclusion, budget and capability conflicts have tests.
- **Blockers/limits:** none technical.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-04 — Global feasibility and resource arbitration

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Evaluate complete candidate strategies against capability,
  ownership, budget/peak, quality, policy, dependency and evidence constraints.
- **Rationale:** Subsystem feasibility is local, not global.
- **Scope:** candidate filter and infeasibility reasons. Out: generic solver.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-03, FND-01/02/03.
- **Acceptance:** infeasible candidates are retained with reasons; no over-budget
  candidate is selected; abstention is explicit.
- **Evidence required:** feasibility matrix and budget-boundary tests.
- **Implementation evidence:** Per-domain aggregate feasibility; 7B 512 MiB abstains, 1.5B 512 MiB and 7B 2 GiB select.
- **Blockers/limits:** native observation granularity.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-05 — Objective arbitration and deterministic selection

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Apply policy-selected lexicographic objectives, normalized
  domain scores, explicit weights and deterministic tie-breaks.
- **Rationale:** Scheduling, residency and I/O optimize different objectives.
- **Scope:** arbitration and explanation. Out: opaque ML selection.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-04, FND-06.
- **Acceptance:** same input gives same plan; hard constraints dominate; the
  winning margin and rejected alternatives are recorded.
- **Evidence required:** scoring and determinism tests.
- **Implementation evidence:** Explicit objective comparator with candidate-id tie-break; determinism test.
- **Blockers/limits:** weight defaults need user review.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-06 — Explainable plan and abstention

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Emit a versioned plan with accepted/rejected candidates,
  conflicts, binding constraints, reservations, confidence, evidence,
  authorization requirements, explanations and limitations; abstain safely.
- **Rationale:** An unexplainable adaptive runtime is not trustworthy.
- **Scope:** plan JSON/human explanation. Out: natural-language-only decisions.
- **Ownership:** RAMforge runtime and CLI.
- **Dependencies:** H-05, FND-05.
- **Acceptance:** every plan answers what/why/what-was-rejected/what-is-unknown;
  abstention has a safe action and reason.
- **Evidence required:** snapshot and review tests.
- **Implementation evidence:** `ShadowPlan` carries structured explanations, conflicts, rejected alternatives, limitations and abstention reasons.
- **Blockers/limits:** none technical.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-07 — Bounded planning and shadow mode

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.1
- **Description:** Enforce proposal/candidate/time bounds and run the planner in
  shadow mode before it can authorize execution.
- **Rationale:** Planning must not stall decode or change behavior unproven.
- **Scope:** bounds, shadow plans, comparison to actual/UnifiedPlanner. Out:
  execution authority.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-06.
- **Acceptance:** decode-boundary planning stays within the configured budget;
  shadow mode performs no native mutation; plans match/beat UnifiedPlanner on
  fixtures before authority is granted.
- **Evidence required:** shadow run reports for real 1.5B/7B workloads.
- **Implementation evidence:** Bounded shadow mode; no apply API; `executed=false` and hypothetical reservations validated.
- **Blockers/limits:** none technical.
- **References:** R10 `DEPENDENCY_AND_SEQUENCE.md`.

### R10-H-08 — Event-driven replanning at safe boundaries

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.1
- **Description:** Replan on arrivals/completions, pressure, prediction error,
  failure, deadline risk, cooldown or policy change, only at documented safe
  boundaries.
- **Rationale:** Static plans cannot react; unsafe replanning corrupts state.
- **Scope:** triggers, revisions, committed-action immutability. Out: mid-graph
  mutation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-07, FND-08, E-01.
- **Acceptance:** committed actions are immutable; pending actions replace
  safely; revisions are rate-limited; no mid-graph claim.
- **Evidence required:** revision traces and failure tests.
- **Implementation evidence:** R10.7 adds priority-aware bounded events
  (safety events survive ordinary saturation), optimization events
  (`experiment_completed`, `candidate_promoted`, `regression_detected`,
  `rollback_completed`) and after-experiment replan records. Optimization
  experiments store events, replans, GEP arbitrations and drops. GEP
  re-arbitration runs at experiment/promotion/recovery boundaries, not per
  token.
- **Blockers/limits:** GEP is not re-run per event; optimization proposals are
  not yet full GEP proposals.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-09 — Controller and planner integration

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.2
- **Description:** Connect authorized global plans to the execution controller,
  reservations, observations and reconciliation without bypass paths.
- **Rationale:** A plan that cannot be applied and observed is only advice.
- **Scope:** plan→action→native→observation path. Out: new native FFI.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-08, FND-08.
- **Acceptance:** every executed action has a plan/action id; no subsystem
  bypasses the controller for class B/C actions.
- **Evidence required:** end-to-end action audit.
- **Implementation evidence:** continuous sessions are gated by a real GEP plan
  and executed through `ExecutionController::execute_continuous`. R10.7
  optimization proposals are arbitrated by `UnifiedPlanner::arbitrate_optimization`
  at experiment and promotion boundaries; recovery proposals are arbitrated
  before controller rollback. Selected proposals are still not applied state.
  `orchestrate execute` builds a shadow plan,
  requires explicit confirmation, re-supplies the workload, authorizes through
  the plan policy, reserves the managed host budget, executes the legacy CPU
  engine, records direct observations, reconciles requested/observed bytes and
  releases the reservation. Unit and real tests cover rejected policy,
  missing confirmation, engine failure and recovery.
- **Blockers/limits:** only the legacy CPU `RunInference` action is executable;
  no other subsystem is routed through the controller yet; native
  allocation acceptance is reported as unsupported rather than reconciled.
- **References:** R10 `TARGET_ARCHITECTURE.md`.

### R10-H-10 — Plan, policy and audit persistence

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.2
- **Description:** Persist bounded plan revisions, policy versions, action
  records, reservations, reconciliation and promotion history in the existing
  versioned store.
- **Rationale:** Decisions must be reproducible and auditable.
- **Scope:** new nested domain and retention. Out: a second profile store.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-05, H-09.
- **Acceptance:** round-trip/load/migration; corrupt data quarantines; retention
  bounds enforced.
- **Evidence required:** persistence and corruption tests.
- **Implementation evidence:** `RuntimeRegistry.shadow_plans` bounded persistence, CLI round-trip, and the additive `OptimizationRegistry` for experiments/promoted config. Loading never makes a shadow plan executable and never bypasses quality/policy for promotion.
- **Blockers/limits:** nested schema migration policy; rollback audit missing.
- **References:** R10 `TARGET_ARCHITECTURE.md`.

## R10-A — Advanced Dynamic Residency

### R10-A-01 — Resource lifetime and active-use enforcement

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.3
- **Description:** Enforce ownership, reference counting, pinning and
  safe-release eligibility before any residency action.
- **Rationale:** A ledger entry is not proof that a resource is inactive.
- **Scope:** lifetime/active-use gating. Out: new native release API.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-01/02, R8-005/006.
- **Acceptance:** active/shared/pinned resources are never selected for
  eviction; release requires the documented boundary.
- **Evidence required:** invariant and failure tests.
- **Implementation evidence:** `ResidencyTransitionCoordinator` rejects pinned
  resources, resources with active references and persistent model weights
  before any release; tests cover each refusal.
- **Blockers/limits:** native final-use proof.
- **References:** R10 `RESOURCE_MODEL.md`.

### R10-A-02 — Per-resource native capability proof

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Prove, per resource and direction, whether movement is
  executable natively, static-only, advisory, unsupported or requires context
  reconstruction.
- **Rationale:** R9's matrix is a classification, not an executable contract.
- **Scope:** capability evidence and refusal. Out: inventing movement.
- **Ownership:** RAMforge runtime + forgeCORE.
- **Dependencies:** FND-03, R9-D.
- **Acceptance:** every claimed movement has a native operation, ownership,
  synchronization and verification; absent evidence means unsupported.
- **Evidence required:** source/runtime proof per operation.
- **Implementation evidence:** the transition coordinator consults
  `CapabilityRegistry::check` and rejects dynamic weight/layer/tensor/KV/expert
  movement as unsupported rather than simulating it.
- **Blockers/limits:** native API.
- **References:** R10 `CURRENT_STATE_AUDIT.md`.

### R10-A-03 — Transition accounting and reservation peaks

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.3
- **Description:** Account source+destination coexistence, temporary buffers and
  metadata during transitions; use the peak in admission.
- **Rationale:** Steady-state accounting undercounts transfers and growth.
- **Scope:** accounting and admission. Out: allocator changes.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-02, R8-FUT-02.
- **Acceptance:** no transition exceeds budget; peak is recorded and reconciled.
- **Evidence required:** measured staging/KV/transfer peaks.
- **Implementation evidence:** managed release records the observed ledger
  peak, verifies it against the budget and reconciles active bytes before and
  after the release.
- **Blockers/limits:** native buffer visibility; peak measurement covers
  RAMforge-managed reservations only.
- **References:** R10 `RESOURCE_MODEL.md`.

### R10-A-04 — Safe migration protocol

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Define quiesce→reserve→transfer→verify→publish→release with
  rollback for resources the substrate can actually move.
- **Rationale:** Movement without synchronization and rollback is unsafe.
- **Scope:** protocol and tests. Out: implementing movement without a native API.
- **Ownership:** RAMforge runtime + forgeCORE.
- **Dependencies:** A-01/02/03, R8-FUT-07.
- **Acceptance:** no publish before verification; failure restores source;
  partial release is reconciled.
- **Evidence required:** native movement experiment.
- **Blockers/limits:** no native relocation API at pin.
- **References:** R10 `EXECUTION_SCENARIOS.md` Scenario 3.

### R10-A-05 — Native release and reclamation verification

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Prove that a supported release actually returns native
  capacity, with before/after observation and partial/failed reclaim reporting.
- **Rationale:** Advisory eviction is not reclamation.
- **Scope:** verification. Out: claiming reclaim when unobservable.
- **Ownership:** RAMforge runtime + forgeCORE.
- **Dependencies:** A-01, R8-FUT-03.
- **Acceptance:** observed before/after bytes; failed/delayed reclaim tracked.
- **Evidence required:** native reclaim experiment.
- **Implementation evidence:** managed reservation release is verified against
  the ledger (before/after active bytes, exact released bytes, peak and
  quiescence). A verification mismatch becomes `recovery-required`, not a
  success. Native reclamation remains unobserved.
- **Blockers/limits:** no safe native reclaim contract.
- **References:** R8-FUT-03.

### R10-A-06 — KV residency and sequence lifecycle

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Manage KV growth, sequence removal/copy/keep and active
  protection at safe boundaries; no paged KV or tier migration claim.
- **Rationale:** Dynamic execution needs clean KV ownership.
- **Scope:** native sequence operations and accounting. Out: KV block paging.
- **Ownership:** RAMforge runtime.
- **Dependencies:** A-01, E-03, R6.1.
- **Acceptance:** removal frees exactly the sequence's KV; refusal is explicit;
  no active sequence is removed.
- **Evidence required:** native KV observation across dynamic lifecycle.
- **Implementation evidence:** continuous completion/cancellation calls
  `ForgeCoreSession::remove_kv_range(seq, 0, None)` between native decodes.
  Remaining siblings continue and match their standalone outputs; removed
  sequence slots are reusable. Refusal or a failed removal becomes
  `recovery-required`, never a success.
- **Blockers/limits:** logical KV removal is verified; physical page
  reclamation is not measured or claimed. No KV tier migration.
- **References:** R10 `CURRENT_STATE_AUDIT.md`.

### R10-A-07 — Weight, tensor and expert residency

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Move from static placement/advisory policy to verified
  runtime weight/tensor/expert movement where native support exists.
- **Rationale:** The core long-term adaptive residency goal.
- **Scope:** movement protocol, ownership and evidence. Out: simulation.
- **Ownership:** RAMforge runtime + forgeCORE + native.
- **Dependencies:** A-02/04/05, R8-FUT-06/07, R10-C.
- **Acceptance:** native movement, synchronization, rollback, measured benefit.
- **Evidence required:** native capability proof and end-to-end benchmark.
- **Blockers/limits:** no native weight/tensor/expert relocation at pin.
- **References:** R8-011, R9-D, R10-001.

## R10-B — Heterogeneous Multi-GPU Execution

### R10-B-01 — Device topology and capability discovery

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Discover devices, memory, backend support, interconnect and
  peer capabilities; record provenance and freshness.
- **Rationale:** Placement cannot generalize from one GPU.
- **Scope:** discovery and topology model. Out: unverified bandwidth claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R8-FUT-05, HW-001/008.
- **Acceptance:** per-device facts are explicit; missing topology is unknown.
- **Evidence required:** inventory from real machines.
- **Blockers/limits:** hardware.
- **References:** R10 `SUBSYSTEM_CONTRACTS.md`.

### R10-B-02 — Static multi-device placement

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Bind forgeCORE static split modes, device lists and tensor
  splits to a validated placement plan. forgeCORE reports a physically
  validated layer split on a two-GPU reference machine; RAMforge has not
  validated it locally and its planner is disconnected from execution.
- **Rationale:** The API exists but the planner is disconnected and unvalidated.
- **Scope:** static layer split; tensor split only as experimental. Out:
  dynamic re-split.
- **Ownership:** RAMforge runtime.
- **Dependencies:** B-01, R8-012.
- **Acceptance:** planner output is the execution input; per-device budgets
  respected; unsupported architecture/mode refuses explicitly.
- **Evidence required:** real multi-device run or blocked report.
- **Blockers/limits:** no second discrete GPU; tensor split limitations.
- **References:** R10 `CURRENT_STATE_AUDIT.md`.

### R10-B-03 — Per-device budgets and KV placement accounting

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Account weights, KV and workspace per device, including
  layer-owned KV and transition peaks.
- **Rationale:** Aggregate VRAM hides per-device exhaustion.
- **Scope:** accounting and admission. Out: KV migration.
- **Ownership:** RAMforge runtime.
- **Dependencies:** B-02, FND-02.
- **Acceptance:** no device exceeds budget; KV location matches layer placement.
- **Evidence required:** native per-device memory breakdown.
- **Blockers/limits:** reporting granularity.
- **References:** R8-FUT-05.

### R10-B-04 — Device-specific evidence and compatibility

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Keep CPU/CUDA/Vulkan and per-device evidence separate; prevent
  cross-device evidence leakage.
- **Rationale:** Backend performance is not interchangeable.
- **Scope:** identity/compatibility. Out: universal performance models.
- **Ownership:** RAMforge runtime.
- **Dependencies:** B-01, PERF-FUT-02/04.
- **Acceptance:** incompatible evidence cannot authorize; intervals reflect
  device identity.
- **Evidence required:** cross-device comparison.
- **Blockers/limits:** hardware.
- **References:** PERF-FUT-04.

### R10-B-05 — Interconnect and transfer cost model

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Model peer/PCIe/host transfer cost and synchronization;
  measure before claiming benefit.
- **Rationale:** Multi-GPU can be slower than single-GPU.
- **Scope:** cost model and measurement. Out: P2P assumptions.
- **Ownership:** RAMforge runtime.
- **Dependencies:** B-03, HW-008.
- **Acceptance:** predicted transfer cost compared with observation; error
  surfaced.
- **Evidence required:** measured transfers.
- **Blockers/limits:** hardware/topology.
- **References:** R10 `RESEARCH_DOSSIER.md`.

### R10-B-06 — Dynamic multi-device re-split and KV migration

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Change device partitioning or move KV after load.
- **Rationale:** Long-term elasticity.
- **Scope:** runtime re-split/migration. Out: static load-time placement.
- **Ownership:** forgeCORE + native.
- **Dependencies:** A-04/06, B-02.
- **Acceptance:** safe re-split with synchronization, rollback and measurement.
- **Evidence required:** native contract.
- **Blockers/limits:** split is fixed at load; no KV migration.
- **References:** R10 `BLOCKERS_AND_OPEN_QUESTIONS.md`.

### R10-B-07 — Fair comparison and failure handling

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Compare multi-device against single-GPU and CPU baselines
  under identical workloads, quality and resource gates; handle device failure.
- **Rationale:** Promotion requires measured benefit, not topology novelty.
- **Scope:** benchmark protocol and failure tests. Out: marketing claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** B-02/05, VAL-05.
- **Acceptance:** no promotion without measured benefit; failure is explicit and
  recoverable.
- **Evidence required:** repeated end-to-end results.
- **Blockers/limits:** hardware.
- **References:** VAL-05.

## R10-C — Intelligent MoE Execution

### R10-C-01 — Architecture-specific expert metadata validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Validate expert count, active experts, tensor names, byte
  ranges and shared/dense components per architecture before planning.
- **Rationale:** Expert arithmetic from names is not execution support.
- **Scope:** metadata and validation. Out: assuming active-expert residency.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R3, R4, R10-FND-03.
- **Acceptance:** unsupported architecture/quantization refuses before load;
  expert bytes are labelled metadata arithmetic.
- **Evidence required:** per-architecture fixtures (DeepSeek2, Mixtral-like,
  `qwen4exp` metadata only).
- **Blockers/limits:** architecture support; quantization gate.
- **References:** R10 `CURRENT_STATE_AUDIT.md`.

### R10-C-02 — Real routing observation and workload characterization

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.5
- **Description:** Retain read-only CPU routing observation, reuse distance,
  per-layer frequency and working-set estimates from real runs.
- **Rationale:** Historical probability is not a guarantee, but it is the only
  real routing evidence available.
- **Scope:** observation and analysis. Out: using routing history as proof of
  future selection.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R4 MoE, R8-010.
- **Acceptance:** observations are bounded, execution-scoped and labelled
  CPU/read-only; no synthetic fixture is acceptance evidence.
- **Evidence required:** real MoE run.
- **Blockers/limits:** no native expert movement.
- **References:** R9 `README.md`, `moe_routing.rs`.

### R10-C-03 — Static expert placement plan

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Produce a typed plan that assigns expert tensors to CPU/GPU
  buffers at load time, using capacity and routing evidence.
- **Rationale:** Static offload is the only expert placement the substrate can
  express.
- **Scope:** plan and validation. Out: executing without a forgeCORE override.
- **Ownership:** RAMforge runtime.
- **Dependencies:** C-01/02, R10-FND-03.
- **Acceptance:** plan covers all expert tensors; per-device budgets respected;
  unsupported tensors refuse.
- **Evidence required:** plan fixtures and budget tests.
- **Blockers/limits:** forgeCORE override exposure.
- **References:** R10 `RESEARCH_DOSSIER.md`.

### R10-C-04 — Executable static expert placement

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Execute the static expert placement through forgeCORE tensor
  buffer overrides and verify the resulting native buffer placement.
- **Rationale:** Planning alone does not change residency.
- **Scope:** load-time placement and verification. Out: dynamic paging.
- **Ownership:** forgeCORE + RAMforge.
- **Dependencies:** C-03, forgeCORE override API.
- **Acceptance:** native placement matches plan; quality/performance measured;
  no silent fallback.
- **Evidence required:** real MoE run with placement readback.
- **Blockers/limits:** forgeCORE does not expose tensor overrides.
- **References:** `common/arg.cpp` static MoE flags.

### R10-C-05 — Dynamic expert paging and prefetch

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Load/unload/prefetch routed experts during execution with
  verified transfers and routing coordination.
- **Rationale:** Static placement cannot fit the largest MoE models.
- **Scope:** expert movement protocol. Out: simulation or metadata-only claims.
- **Ownership:** forgeCORE + native.
- **Dependencies:** C-04, A-04, R8-FUT-06.
- **Acceptance:** verified expert bytes/load/unload, quality preservation and
  measured benefit.
- **Evidence required:** native expert API and real execution.
- **Blockers/limits:** no native expert movement API.
- **References:** R8-FUT-06, R10-003.

### R10-C-06 — Routing-to-I/O coordination

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Coordinate next-layer expert prediction, read requests,
  buffer ownership and compute without stalling unrelated work.
- **Rationale:** Expert paging is useless if reads and compute cannot overlap.
- **Scope:** coordination and evidence. Out: assuming routing predictability.
- **Ownership:** RAMforge runtime.
- **Dependencies:** C-05, D-03/04.
- **Acceptance:** measured overlap, bounded buffers, routing-miss handling.
- **Evidence required:** real expert-streaming pipeline.
- **Blockers/limits:** C-05.
- **References:** R10 `EXECUTION_SCENARIOS.md`.

### R10-C-07 — Expert failure and quality behavior

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Define behavior when an expert is unavailable, a transfer
  fails, routing changes, or quality degrades.
- **Rationale:** MoE failures must not silently change model semantics.
- **Scope:** failure policy and tests. Out: modifying model math.
- **Ownership:** RAMforge runtime.
- **Dependencies:** C-05, VAL-06/09.
- **Acceptance:** explicit failure/fallback; no silent expert substitution;
  quality gate preserved.
- **Evidence required:** fault injection on real MoE execution.
- **Blockers/limits:** C-05.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-C-08 — 177B exploratory validation (subsequent MoE target)

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.5
- **Description:** Retained as the subsequent MoE validation target after
  NemoChonk (primary ordering updated by N0 on 2026-12-20). Validate
  `Qwen3.8-177B-Flash-Next` execution only after architecture,
  quantization, KV, tokenizer and expert strategy are proven; N0 does not
  remove or replace this objective.
- **Rationale:** It remains a demanding local MoE target but is no longer the
  primary next target; it is not an R10 acceptance requirement.
- **Scope:** explicit validation campaign. Out: executing during R10 planning,
  during N3, or using it as a mandatory gate.
- **Ownership:** RAMforge + forgeCORE + native pin decision.
- **Dependencies:** C-01/04/05, HW-006, R9 correction; prove the primary
  NemoChonk path first where feasible.
- **Acceptance:** real load/inference/quality/resource evidence; no OOM crash.
- **Evidence required:** end-to-end run.
- **Blockers/limits:** `qwen4exp`/IQ gate; no expert movement; 80 GB.
- **References:** R10 `CURRENT_STATE_AUDIT.md`; N0 report under
  `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/`.

### R10-C-09 — NemoChonk primary MoE target and pre-inference gates

- **Status:** N0 metadata characterization complete (research/docs only);
  **N1 generic metadata/admission hardening implemented and tested**
  (`5d93e4bda5582ab68890d67f1d513a52b75db517` +
  `50fb8b0b6f515f39f8895f0936e815a138caccd2`, 2026-12-20); **N2 execution gap
  analysis and implementation design complete (design/docs only, 2026-12-20)**;
  **N2-R bounded CPU execution foundations implemented and tested**
  (`795250e48cca8ee9f771104a64c3bc2fc72a935d` + docs
  `332d02b196f94c996e73c2c4c5bd03382a42695e`, 2026-12-22; 1,303 tests passed /
  0 failed / 138 ignored); **N2-I provider-readiness convergence complete
  (RAMforge docs/coordination only, 2026-12-22)**: provider-contract readiness
  **GO** for N2-R bounded CPU path (no forgeCORE change required; pin
  `55166f9` unchanged), mandatory native/NemoChonk prerequisites listed below,
  and **decision: NO-GO for starting NemoChonk bounded CPU N3 at this
  baseline**; **M5 bounded CPU runtime safety closure implemented and tested
  (2026-12-22, code `56af2c6`)**: X1 effective context/sequence/batch policy
  enforcement, effective-requirement re-admission and typed rejection/unload
  cleanup; X2 finite-logit rejection before sampling/generation; 11 new tests,
  workspace 1,314 passed / 0 failed / 138 ignored parallel+serial; **M1–M4
  NemoChonk native readiness phase baseline assessed (2026-12-22, Hub
  coordination):** M1 design-only proposed target `517de4be6`/`b13531` (14
  patches need semantic re-authoring; target unbuilt; provider N2.2 #12 open
  with no evidence), M2 target runtime guarantees unverified (RAMforge policy/
  M5 synthetic ready), M3 authoritative state bytes absent/unknown, M4
  `tekken-num3` source-only/unvalidated; **N3 NO-GO**; **M1–M4 provider/native
  implementation, pin adoption, target validation and M6/N3 remain NOT
  AUTHORIZED / NOT STARTED**; N2.2 delivery reassessment (2026-12-22) confirms
  provider public `38ee3ed` target `517de4be6`/`b13531`, 14 patches/30 files,
  clean CPU/CUDA builds, workspace CPU 544/0/78, CUDA fixture/contract hardware
  44/44, public API/source-contract compatibility accepted at provider level;
  **separately scoped RAMforge pin-adoption/native rebuild/relink/workspace
  verification required; M1 remains In Progress/open, M2–M4 Blocked, N3
  NO-GO; no model load or inference attempted; manual validation NOT TESTED.**
- **Priority:** P1 (N1/N2-R/N2-I/M5 RAMforge scope complete; provider contracts
  ready for bounded CPU and X1/X2 consumer gaps closed; M1–M4 phase baseline
  recorded with NO-GO; N3 blocked by separately authorized native pin
  advancement/rebase, target validation and M6 authorization; no N2/N3
  implementation authorization)
- **Phase:** pre-inference characterization / execution-gap design / future
  MoE execution
- **Description:** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (`nemochonk`)
  is the primary upcoming MoE target; 177B remains subsequent (R10-C-08). N0
  metadata-only characterization completed 2026-12-20. N1 completed generic
  RAMforge-only hardening: exact MXFP4 17-byte format geometry/physical
  storage summary, shared native-`ne[2]` MoE expert-axis/layout validation and
  corrected catalog/byte arithmetic, structured per-layer KV + explicit K/V +
  SSM/indexer metadata, consistent inspect/plan/memory/forecast KV accounting
  with native padding and explicit unknowns, and staged capability assessment;
  N0 NemoChonk metadata regressions corrected while execution remains
  unsupported. N2 completed the execution-path trace and design: native lacks
  `nemochonk` and `tekken-num3`; hybrid KV/SSM/indexer semantics and provider
  MXFP4/callback support are unresolved; corrected active working set is
  5.945 GiB vs 15.39 GiB host / 4 GiB VRAM; recommended first bounded N3 is
  CPU-only canonical file-backed mmap/no-repack/no-prefetch tiny context with
  explicit-token/finite-logit determinism, measured admission and typed
  capacity rejection if admission fails; GPU streaming/async overlap deferred
  to N4. N2-I convergence confirmed no forgeCORE provider change is required
  for the bounded CPU path and recorded the exact N3 gates; M5 completed X1/X2
  RAMforge consumer safety closure. See
  `docs/research/M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/README.md`,
  `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`,
  `docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/` and N1
  report.
- **Scope:** N1 (implemented/tested) generic RAMforge metadata/accounting/
  capability foundations; N2 (design complete, docs/coordination only)
  execution gap analysis/implementation design/provider handoff #21; N2-R
  (RAMforge-only implementation/tests complete) bounded CPU policy/admission,
  file-backed residency contract, service lifecycle/typed rejection, explicit
  token-ID input path and CLI `serve --bounded-cpu`; N2-I (RAMforge
  docs/coordination convergence complete) provider readiness reconciliation,
  capability-to-owner matrix, provider-vs-N2-R mismatch register (X1 effective
  padded context policy, X2 finite-logit guard), mandatory vs optional/deferred
  N3 gates and explicit decision (provider-contract readiness GO; **N3
  NO-GO now**); M5 (RAMforge implementation/tests complete) X1 effective
  native context/sequence/batch policy validation, effective-requirement
  re-admission, typed rejection/unload cleanup, and X2 finite-logit rejection
  before all sampling/generation paths; N2 provider/native implementation of
  `nemochonk` architecture/hybrid components, MXFP4 routed layout/compute,
  tokenizer and KV/SSM/indexer state plus separately authorized pin/native-
  manifest adoption (not authorized/not started); N3 first bounded CPU
  canonical real-inference smoke only after M1–M4/M6 prerequisites (native pin
  advancement + 14-patch rebase/adoption, target residency/memory/state/
  tokenizer validation, explicit N3 authorization; M1–M4 readiness phase
  baseline assessed with NO-GO; not started/not authorized). Larger
  out-of-core/expert-streaming/async overlap work requires separate
  provider/native contracts and existing async Stage 0/provider adoption gates.
- **Ownership:** RAMforge (N0/N1/N2 design/N2-R/N2-I convergence/M5/M1–M4
  consumption and N3); forgeCORE + native upstream/pin (N2-I provider contracts
  sufficient for bounded CPU; native NemoChonk/`tekken-num3`/hybrid-state
  implementation, target baseline migration/target measurements separate
  authorization); 177B subsequent.
- **Dependencies:** N1 before N3 (complete for generic scope); N2-R bounded CPU
  foundations complete; N2-I provider readiness convergence complete; M5
  runtime safety closure complete (X1/X2); M1–M4 evidence baseline recorded
  with NO-GO: M1 design-only target `517de4be6`/`b13531` (14 patches need
  re-authoring, target unbuilt; N2.2 provider #12 open), M2 target
  residency/memory/effective-config/cleanup unverified, M3 authoritative
  KV/SSM/indexer state bytes absent, M4 `tekken-num3` source-only/unvalidated;
  remaining mandatory N3 gates M1–M4/M6 before N3; N3 before larger
  out-of-core or overlap claims; 177B after proven primary path where feasible.
- **Acceptance:** N0 report/evidence index + roadmap/index/Hub sync (done);
  N1 generic consistency/resolution tests and fail-closed capability status
  (done: 1,291 tests passed / 0 failed / 138 ignored parallel+serial,
  synthetic fixture + NemoChonk metadata-only CLI regression checks, no
  model load/inference); N2 execution-path trace, blocker/ownership matrix,
  memory feasibility, recommended N3 scope, validation criteria and provider
  handoff (done/docs-only); N2-R bounded CPU foundations implementation/tests
  (done: workspace 1,303 passed / 0 failed / 138 ignored parallel+serial;
  12 new tests; no model load/inference; 12 targeted tests re-verified in
  N2-I); N2-I convergence report, capability-to-owner matrix, mismatch
  register, prerequisites and decision (done/docs+coordination only:
  provider-contract readiness GO; NemoChonk N3 NO-GO now; no provider/native/
  pin/model/hardware change); M5 runtime safety closure implementation/tests
  (done: code `56af2c6`; 11 new tests; workspace 1,314 passed / 0 failed / 138
  ignored parallel+serial; X1/X2 resolved; check/clippy exit 0; no real model/
  context/hardware validation); M1–M4 readiness baseline matrix/ownership/
  dependencies/NO-GO decision (done: Hub phase/outcome items + RAMforge report
  `docs/research/M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`;
  M1 design-only/target unbuilt, M2-M4 unverified/blocked; no target build or
  model/hardware evidence); M1 follow-up N2.2 tracking snapshot (done:
  RAMforge report `docs/research/M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/README.md`
  / issue #26; forgeCORE N2.2 #12 OPEN/no public evidence, M1 remains open,
  M2–M4 blocked, consumer evidence checklist/contract review recorded); M1
  N2.2 provider delivery consumer reassessment (done: report
  `docs/research/M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md` /
  issue #27; provider N2.2 `38ee3ed` evidence reviewed and accepted at
  provider baseline/source-contract level; separately scoped RAMforge pin
  adoption/rebuild/relink/consumer workspace verification still required; M1
  open, M2–M4 blocked, N3 NO-GO); M1 b13531 candidate consumer validation
  review (done: report
  `docs/research/M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md` / issue #28;
  isolated target manifest 14/30 verified, independent clean CPU/CUDA builds,
  pin-only compile + bounded 7-file metadata/verifier migration tests
  **1,314 passed / 0 failed / 138 ignored** CPU and CUDA-linked, source/API
  compatible, no behavioral failures; recommendation **GO WITH PREREQUISITES**
  for separately authorized production adoption; production pin unchanged;
  M1 open, M2–M4 blocked, N3 NO-GO); M1 N2.3 provider successor consumer
  review (done: report
  `docs/research/M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md` / issue #29;
  N2.3 `8fe14e3`/`9d11a9e` provenance/diff verified, patch 0006 paged
  multi-stream splitter fix, `deepseek41`/`hy_v4_flash` internal bounds fixes,
  no public API/ABI change; manifest/builds/migrated tests **1,314/0/138**
  CPU/CUDA-linked; source/API compatible, recommendation **GO WITH
  PREREQUISITES** for separate production adoption; production pin unchanged;
  M1 open, M2–M4 blocked, N3 NO-GO); M1 N2.3 production pin adoption &
  native integration (done: report
  `docs/research/M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md` / issue #30;
  adopted forgeCORE `8fe14e3` / native `b13531` + manifest `65a4b14b` 14/30;
  bounded migration + verifier/docs; fresh canonical CPU/CUDA native builds;
  full non-model workspace **1,314 passed / 0 failed / 138 ignored** CPU and
  CUDA-linked; M1 production adoption complete/closed; NemoChonk readiness
  assessment ~34% (range 28–40%; execution gates blocked); M2–M4 blocked,
  N3 NO-GO); M2-A NemoChonk bounded CPU load & residency validation (done:
  report `docs/research/M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md` / issue #31; actual target metadata
  inspected; bounded CPU serve rejected `required_resources_unknown` before
  tokenizer/native load; no model load/context/inference; clean failure path;
  M2 blocked on M3 hybrid-state facts, M3/M4 blocked, N3 NO-GO); M3-A NemoChonk
  hybrid state semantics & memory accounting (done: report
  `docs/research/M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md` / issue #32;
  adopted b13531 source layout + strict RAMforge accounting/tests; target
  metadata-only probes 59,441,152 B state at context 64/effective 256 cells
  F16 [attention KV 2,097,152 + indexer 524,288 + recurrent/SSM 56,819,712],
  unknown requirements empty; no model/context/tokenizer/inference; workspace
  1,319 passed/0 failed/138 ignored; fail-closed preserved; M3 source-fact/
  accounting outcome complete, M2 blocked pending separate M2-A retry, M4
  independent/blocked, N3 NO-GO; readiness ~39%); M3-B NemoChonk native
  bring-up & readiness convergence (done: report
  `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/README.md`
  / issue #33; bounded CPU-only F16/F32 target admission, native load with
  all 1,048 tensors host+file-backed, ready context 64→256 cells, native
  context bytes 59,441,152/62,062,592 B exact M3-A match, compute 2,095,840 B,
  provider-native `tekken-num3` validated, RAMforge service routed to provider
  tokenizer, multi-shard mapping diagnostics fixed, service unload terminated;
  workspace 1,322 passed/0 failed/138 ignored; no inference/decode/CUDA/N3;
  M2/M4 readiness resolved, M1–M4 phase Done, N3 NO-GO; readiness ~66%);
  N4 NemoChonk execution readiness & runtime contract convergence (done:
  report `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/README.md`
  + `N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md`; staged capability registry and
  inference fail-closed gates, provider-native tokenizer contract and
  call-site inventory, unload report + 3-cycle plateau lifecycle evidence,
  bounded execution contract and N3 acceptance spec; workspace 1,327 passed/
  0 failed/140 ignored; artifact unchanged; no inference/decode/N3; N3 NO-GO;
  readiness ~78%); N2 provider/native support with matching
  verified native manifest and authorized adoption (not started/not
  authorized); N3 bounded real-inference evidence or typed capacity rejection
  with measured memory admission (not started); no performance or
  manual-validation claim without executed evidence.
- **Blockers/limits:** pinned native tree lacks `nemochonk` and rejects
  `tekken-num3` (0 matching source files); proposed target `517de4be6`/`b13531`
  design-only, all 14 patches fail direct apply and require semantic
  re-authoring, target unbuilt/untested; several tensor families/hybrid state
  layouts unestablished; N2-I confirmed no provider API change needed for
  bounded CPU but native pin advancement + 14-patch rebase/adoption is
  unauthorized/not started; M3-A established authoritative source-derived
  NemoChonk hybrid state accounting (attention KV/indexer/recurrent SSM) and
  RAMforge represents the validated layout (59,441,152 B at context 64/256
  cells F16 on target metadata), while unsupported/incomplete variants still
  reject `RequiredResourcesUnknown` and `state_size` is serialization only;
  X1 effective context/sequence and X2 finite-logit gaps resolved in
  RAMforge code/tests (no real model context/inference validation yet); M2
  target residency/memory/cleanup and post-context state validation
  unmeasured; M4 tokenizer validation/parity absent; RAMforge legacy executor and
  capability registry mark execution unsupported; **M3-B update (2026-12-23):**
  target bounded CPU load/context/residency/accounting and service unload are
  now hardware-validated (F16/F32; all 1,048 tensors host+file-backed; native
  context bytes match M3-A exactly; 0 resident model mappings without prefetch
  or decode), provider-native `tekken-num3` tokenizer is validated and
  RAMforge service text paths now route through it; inference/decode/logits/
  determinism/generation remain untested/not authorized (N3 NO-GO), generic
  `nemochonk` execution registration/preflight remains unsupported, in-process
  post-unload RSS did not return to baseline (process exit clean), and legacy
  non-service tokenizer call sites remain pure-Rust; **N4 update (2026-12-23):**
  `nemochonk` staged capability/preflight is explicit (metadata/load/context/
  provider-native tokenizer supported; inference execution not-yet); service/
  CLI/benchmark inference gates fail closed; authoritative provider tokenizer
  contract covers loaded target paths; unload report + 3-cycle plateau evidence
  (mappings 2→0, service terminated, RSS plateau after initial retention,
  allocator attribution partial); bounded execution contract and N3 minimal
  inference acceptance spec complete. Remaining blockers: N3 explicit
  authorization + scoped activation path, decode-time resource delta/finite
  logits/determinism/text/streaming/inference evidence untested; CUDA
  unsupported; MXFP4 is unsupported in
  legacy list, provider safe `DType`/`QuantFormat`/GGUF inspect and
  dynamic-expert validated dtypes (`F32`, `Q4_K`, `Q5_0`, `Q8_0` only);
  native CPU/CUDA MXFP4 kernels exist but are unvalidated on this architecture;
  native page API whole-tensor blocker for expert-granular residency; 53.38 GB
  artifact vs 15.39 GiB host RAM / 4 GiB VRAM (observed ~6.4 GiB available at
  N2-I refresh) with active working set 5.945 GiB; per-layer zero-entry
  KV/non-KV state semantics unvalidated (unknown by N1); canonical mmap target
  memory feasibility unproven; no target load/inference or manual validation.
- **References:** `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md`
  (and `EVIDENCE_INDEX.md`, `evidence/derived_metadata.json`);
  `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md`;
  `docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md`;
  `docs/research/N2R_BOUNDED_CPU_EXECUTION_FOUNDATIONS_2026-12-22/README.md`;
  `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md`;
  `docs/research/M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/README.md`;
  `docs/research/M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/README.md`;
  `docs/research/M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/README.md`;
  `docs/research/M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md`;
  `docs/research/M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md`;
  `docs/research/M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md`;
  `docs/research/M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md`;
  `docs/research/M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md`;
  `docs/research/M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/README.md`;
  `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/README.md`;
  `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/README.md`;
  `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/N3_MINIMAL_INFERENCE_ACCEPTANCE_SPEC.md`;
  RAMforge Hub tracking issues #17 (N0, closed/Done), #18 (N1, closed/Done)
  / shared item `PVTI_lAHOBCifs84BwXpczhTQmEs`, #20 (N2 tracking) / shared
  item `PVTI_lAHOBCifs84BwXpczhTRQkQ`, #22 (N2-R tracking) / shared item
  `PVTI_lAHOBCifs84BwXpczhT3ERg`, #23 (N2-I convergence tracking) / shared
  item `PVTI_lAHOBCifs84BwXpczhT4BGc`, #24 (M5 tracking) / shared item
  `PVTI_lAHOBCifs84BwXpczhT4fgo`, #25 (M1–M4 readiness assessment) / shared
  phase `PVTI_lAHOBCifs84BwXpczhT5-Ps`, outcomes M1
  `PVTI_lAHOBCifs84BwXpczhT5-S4`, M2 `PVTI_lAHOBCifs84BwXpczhT5-WE`, M3
  `PVTI_lAHOBCifs84BwXpczhT5-Yk`, M4 `PVTI_lAHOBCifs84BwXpczhT5-bU`, issue
  #26 / item `PVTI_lAHOBCifs84BwXpczhT67E8` (M1 follow-up tracking), issue
  #27 / item `PVTI_lAHOBCifs84BwXpczhT8PCo` (N2.2 delivery reassessment), issue
  #28 / item `PVTI_lAHOBCifs84BwXpczhT8vxw` (M1 b13531 consumer validation
  review), issue #29 / item `PVTI_lAHOBCifs84BwXpczhUEXiw` (M1 N2.3 provider
  successor consumer review), issue #30 / item `PVTI_lAHOBCifs84BwXpczhUEpmE`
  (M1 N2.3 production pin adoption & native integration), issue #31 / item
  `PVTI_lAHOBCifs84BwXpczhUFl8g` (M2-A NemoChonk bounded CPU load validation),
  issue #32 / item `PVTI_lAHOBCifs84BwXpczhURUbw` (M3-A NemoChonk hybrid state
  semantics & memory accounting), issue #33 / item `PVTI_lAHOBCifs84BwXpczhUSeiQ`
  (M3-B NemoChonk native bring-up & readiness convergence),
  N2
  handoff #21 resolved/closed (`PVTI_lAHOBCifs84BwXpczhTRVXk`), and N2-I
  provider-readiness brief (forgeCORE #10 /
  item `PVTI_lAHOBCifs84BwXpczhT3NdQ`, closed/Done); forgeCORE N2.1 design
  #11 / item `PVTI_lAHOBCifs84BwXpczhT4ISo` done, N2.2 provider #12 done /
  item `PVTI_lAHOBCifs84BwXpczhT57vg` Done.

## R10-D — Advanced I/O and Execution Pipeline

### R10-D-01 — Phase-separated pipeline instrumentation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Measure read, transfer, wait, compute and end-to-end time per
  layer/iteration with execution identity.
- **Rationale:** Overlap cannot be proven without separated phases.
- **Scope:** instrumentation and bounded traces. Out: per-token unbounded logs.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-05, R9-C.
- **Acceptance:** phase totals reconcile with wall time within a stated error;
  trace is bounded.
- **Evidence required:** real inference traces.
- **Blockers/limits:** native/backend timestamps.
- **References:** R10 `VALIDATION_STRATEGY.md` Gate 4.

### R10-D-02 — Legacy CPU layer prefetch and double-buffering

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Load the next layer while computing the current one, with
  explicit budget charges, buffer ownership, cancellation and release.
- **Rationale:** The legacy engine currently loads then computes serially.
- **Scope:** real model compute/read overlap. Out: synthetic consumer claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-01, R9-A/C.
- **Acceptance:** output equality; measured overlap or honest negative result;
  budget never exceeded; cancellation safe.
- **Evidence required:** serial vs double-buffered real inference.
- **Implementation evidence:** `forward_single_streaming_overlapped` loads
  layer N+1 on a scoped thread while layer N computes. On 1.5B q4/512 MiB the
  hidden state matched the serial path exactly, 27 layers were prefetched,
  27 load/compute intervals intersected, 748.4 ms of overlap was measured and
  wall time fell 20.6%. Budget is still enforced by `MemoryBudget`; layers that
  cannot coexist fall back to serial.
- **Blockers/limits:** two-layer residency; decoded-layer cache bypass;
  cancellation is not yet threaded through this path.
- **References:** R9 `README.md`.

### R10-D-03 — Buffer pools, backpressure and cancellation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Integrate bounded buffer pools and backpressure with the
  controller; propagate cancellation and failure without deadlock or leaks.
- **Rationale:** R9 proved the primitive; it is not integrated with execution.
- **Scope:** pool lifecycle and failure propagation. Out: unbounded queues.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-01, FND-08.
- **Acceptance:** peak in-flight bytes bounded; mid-run cancellation terminates;
  injected failure releases buffers.
- **Evidence required:** integration/fault tests.
- **Blockers/limits:** none technical.
- **References:** R9 `streaming.rs`.

### R10-D-04 — Read prioritization and prefetch prediction

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.3
- **Description:** Prioritize critical-path reads and use bounded prediction for
  prefetch; avoid wasting bandwidth on low-confidence hints.
- **Rationale:** Storage bandwidth is the bottleneck for oversized models.
- **Scope:** scheduling/prediction policy. Out: cache eviction guarantees.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-01/03, F-01.
- **Acceptance:** critical path improves or is unchanged; wasted prefetch
  reported; bounds enforced.
- **Evidence required:** workload comparison.
- **Blockers/limits:** prediction accuracy.
- **References:** R2/R9.

### R10-D-05 — ForgeCore read/staging/transfer/compute pipeline

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Integrate bounded reads, staging, H2D and compute through a
  safe forgeCORE boundary with verified overlap.
- **Rationale:** The legacy path does not make ForgeCore out-of-core.
- **Scope:** pipeline contract and evidence. Out: native source changes.
- **Ownership:** forgeCORE + RAMforge.
- **Dependencies:** D-01/03, R9-001, forgeCORE streaming contract.
- **Acceptance:** real model execution with separated phases and measured
  overlap; no static-placement-only claim.
- **Evidence required:** ForgeCore execution evidence.
- **Blockers/limits:** no controlled weight streaming.
- **References:** R9-001, R10-005.

### R10-D-06 — Runtime storage hierarchy and cache policy

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.3
- **Description:** Model NVMe/SSD/HDD/host/device tiers with explicit cache
  state, readahead, O_DIRECT policy and measured bandwidth.
- **Rationale:** Storage is part of execution; page cache is not controlled.
- **Scope:** classification, policy and measurement. Out: destructive cache
  experiments.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-01, R9-A, R9-005.
- **Acceptance:** mechanism labels correct; no cache-served throughput claimed
  as physical; policy comparison measured.
- **Evidence required:** warm/cold/physical traces.
- **Blockers/limits:** cache control.
- **References:** R10-006.

### R10-D-07 — CPU/GPU pipeline overlap

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.3
- **Description:** Measure and coordinate staging transfers with compute,
  including stream/event identity and wait evidence. Staging is currently
  whole-layer, CUDA-only and boundary-committed; native reports no general
  transfer/compute overlap contract.
- **Rationale:** Asynchronous APIs do not prove overlap.
- **Scope:** staging-local overlap and evidence. Out: dynamic weight migration
  or a general async contract.
- **Ownership:** RAMforge runtime + forgeCORE.
- **Dependencies:** D-03/05, R8-007.
- **Acceptance:** measured staging overlap and end-to-end effect; no claim from
  async return alone; negative results recorded.
- **Evidence required:** real transfer/compute traces.
- **Blockers/limits:** one in-flight transfer, first GPU only, no general fence.
- **References:** R8 transfer report, CUDA stream docs.

### R10-D-08 — End-to-end pipeline acceptance

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.3
- **Description:** Compare serial vs pipelined inference on real models with
  quality, memory, transfer, latency and throughput evidence.
- **Rationale:** A pipeline is useful only if the end-to-end result improves or
  the negative result is documented.
- **Scope:** benchmark protocol. Out: synthetic consumers.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-02/05/07, VAL-04.
- **Acceptance:** reproducible comparison; quality preserved; no hidden resource
  violation.
- **Evidence required:** raw runs and statistics.
- **Implementation evidence:** three release trials of the real 1.5B serial vs
  overlapped forward: median serial 374.45 ms, overlapped 332.34 ms, 219 ms
  measured overlap, 93.0% temporal overlap, identical hidden state. Under a
  separate continuous load, temporal overlap remained 93.8% but wall time rose
  to ~1009 ms overlapped / ~1142 ms serial. This is process-level coexistence,
  not shared-context integration. See `R10_5_OPTIMIZATION_2026-12-09.md`.
- **Blockers/limits:** legacy CPU only; no ForgeCore/GPU pipeline; short-run
  variance remains workload- and cache-dependent.
- **References:** VAL-04.

## R10-E — Continuous Adaptive Scheduling

### R10-E-01 — Iteration-level running set

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Replace one-shot batch formation with a running set that is
  re-evaluated at each decode-iteration boundary.
- **Rationale:** This is the highest-confidence dynamic capability at the
  current substrate.
- **Scope:** running set, token budget, batch assembly. Out: mid-graph mutation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-04, R7-CORE.
- **Acceptance:** per-request output identity; no native limit violation;
  terminal-state invariants preserved.
- **Evidence required:** real batched/sequential comparison.
- **Implementation evidence:** `runtime_intel::continuous::run_continuous_session`
  rebuilds one mixed native batch per iteration from decoding and prefilling
  sequences. Real SmolLM2 and 1.5B sessions matched standalone/batched greedy
  outputs; no native `n_batch`/`n_seq_max` violation was observed.
- **Blockers/limits:** no mid-graph mutation (out of scope).
- **References:** R10-004, R7-NEXT.

### R10-E-02 — Dynamic arrivals and waiting queue

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Admit requests arriving during execution at iteration
  boundaries, within token/KV/resource budgets.
- **Rationale:** Static batches waste slots and inflate queue wait.
- **Scope:** arrival admission/deferral. Out: preemption without safety.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01, R10-FND-02.
- **Acceptance:** bounded latency/fairness; no overcommit; deferral is explicit.
- **Evidence required:** arrival-stream benchmark.
- **Implementation evidence:** iteration- and wall-clock-offset arrivals are
  admitted only at boundaries within free sequence slots, token budget,
  `DualAdmission` limits and the reservation ledger. Real test:
  request 1 admitted at iteration 0 and decoding; request 2 admitted at
  iteration 2 while request 1 was still decoding. A bounded 24-request soak
  completed 24/24 with max active 3 and ledger 0.
- **Blockers/limits:** no preemption; fairness is priority/aging plus
  fair-share prefill, not weighted cost accounting.
- **References:** Orca/vLLM evidence.

### R10-E-03 — Sequence completion, cancellation and KV removal

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Remove completed/cancelled sequences without ending the
  batch; release KV via native sequence operations at boundaries.
- **Rationale:** Completed work must not hold slots or KV.
- **Scope:** removal and verification. Out: mid-graph removal.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01, A-06.
- **Acceptance:** remaining outputs identical; KV release verified; refusal
  handled explicitly.
- **Evidence required:** native sequence lifecycle test.
- **Implementation evidence:** completing/cancelling one sequence removes only
  its native KV range and returns its slot. Real test: request 2 completed at
  iteration 9 while request 1 continued to iteration 15 with identical output;
  cancellation of request 1 left its sibling completed correctly.
- **Blockers/limits:** physical reclamation is not claimed; partial removal
  refusal is reported as recovery-required.
- **References:** R7N-004.

### R10-E-04 — Safe native interruption contract

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Expose a forgeCORE abort contract with callback lifetime,
  thread safety, return semantics, KV rollback and observation. The native
  callback is CPU-only; CUDA interruption requires new native code.
- **Rationale:** The native callback exists, but RAMforge cannot safely use it.
- **Scope:** CPU contract and tests. Out: native source changes or CUDA claims.
- **Ownership:** forgeCORE + RAMforge.
- **Dependencies:** R7N-002/008, forgeCORE.
- **Acceptance:** abort at a defined boundary; no corrupted other sequences;
  rollback observed; cancellation latency measured.
- **Evidence required:** native interruption experiment.
- **Blockers/limits:** forgeCORE does not expose the setter; CUDA has no abort.
- **References:** R10 `CURRENT_STATE_AUDIT.md`.

### R10-E-05 — Dynamic batch reconstruction and priority

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Rebuild membership after completion, arrival or priority
  change without duplicate/lost requests.
- **Rationale:** Static membership underutilizes the batch.
- **Scope:** membership transitions. Out: mid-decode mutation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01/02/03.
- **Acceptance:** deterministic membership; no request duplication/loss; trace
  explains changes.
- **Evidence required:** transition trace.
- **Implementation evidence:** per-iteration records capture admitted,
  completed, cancelled, failed, decoding, prefilling, batch sequences and batch
  tokens. Membership is rebuilt without duplication or loss in unit, real and
  soak runs.
- **Blockers/limits:** no mid-decode priority preemption.
- **References:** R7N-005.

### R10-E-06 — Per-request sampling, stop and isolation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Preserve independent sampling, EOS/stop/max/context and
  failure isolation across dynamic membership.
- **Rationale:** Dynamic batching must not leak state between requests.
- **Scope:** sampling/stop/output isolation. Out: shared sampling state.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01/03, R7-CORE.
- **Acceptance:** output identity for deterministic settings; one failure does
  not change others; stop reasons correct.
- **Evidence required:** mixed stop/EOS/failure test.
- **Implementation evidence:** each request owns its sampler and seeded RNG;
  EOS/stop/max/context are checked independently. Sampling failure removes only
  that request. A native `decode` failure is treated as context-level: all
  active requests are failed and reservations released, never silently reused.
- **Blockers/limits:** native batch failure cannot be attributed to one
  sequence at the current API.
- **References:** R7 correction handoff.

### R10-E-07 — Cost-aware fairness and deadlines

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.4
- **Description:** Account prompt/output cost, priority, aging and deadlines in
  admission and ordering.
- **Rationale:** Count-based fairness is insufficient for heterogeneous work.
- **Scope:** policy and metrics. Out: starvation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-02, R7X-002/005.
- **Acceptance:** weighted share/starvation bounds; deadline misses reported.
- **Evidence required:** mixed workload comparison.
- **Implementation evidence:** existing priority/aging policies are retained;
  prefill tokens are fair-shared across all prefilling requests so a long
  prompt cannot monopolize every iteration. Deadlines are carried into the
  scheduler and expiry is mirrored into outcomes.
- **Blockers/limits:** no weighted service/cost share or starvation proof.
- **References:** R7X-002.

### R10-E-08 — Cancellation, backpressure and failure recovery

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Propagate cancellation, queue pressure and native/partial
  failures through the dynamic scheduler without leaking state.
- **Rationale:** Dynamic execution increases failure surface.
- **Scope:** failure/backpressure paths. Out: unsafe interruption.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-03/06, FND-08.
- **Acceptance:** every request terminal; reservations released; no
  cross-request corruption.
- **Evidence required:** fault injection.
- **Implementation evidence:** cancellation at a boundary, reservation-release
  failure, sampling failure, native-step failure, iteration-budget exhaustion,
  queue pressure and duplicate completion are covered. Every terminal report
  checks ledger active bytes and remaining sequence slots.
- **Blockers/limits:** no arbitrary in-flight interruption; native-step failure
  is session-level.
- **References:** R7X-007, VAL-09.

### R10-E-09 — Continuous scheduler soak and evidence

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.4
- **Description:** Run prolonged arrival streams with bounded queue, memory and
  evidence; report latency/fairness/terminal-state distributions.
- **Rationale:** Short runs cannot prove dynamic stability.
- **Scope:** soak and reporting. Out: production daemon scope.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01..08, R7X-001.
- **Acceptance:** no leak/hang; bounded collections; stable percentiles.
- **Evidence required:** time series and final audit.
- **Implementation evidence:** R10.7 two 128-request mixed release sessions:
  128/128 completed each, 0 failed, 0 rejected, 595/662 iterations, active
  peak 4, queue peak 101, ledger 0, sequences 0, 12 adaptations; priority
  queue-wait medians 2007/1501.5/729/0 ms; 396 events emitted, 128 retained,
  268 dropped by bound. Still bounded, not multi-hour.
- **Blockers/limits:** runtime cost; no multi-hour soak or production daemon.
- **References:** R7X-001.

## R10-F — Predictive Runtime Intelligence

### R10-F-01 — Global prediction targets

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Define predictions for host/VRAM pressure, KV growth, I/O and
  transfer pressure, queue wait, pipeline congestion, migration cost, device
  contention and workload change.
- **Rationale:** R2 predicts isolated configuration metrics, not coordinated
  consequences.
- **Scope:** target definitions and evidence sources. Out: new opaque model.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R2, FND-05, H-09.
- **Acceptance:** each target has units, scope, evidence source, interval and
  abstention rule.
- **Evidence required:** target-by-target validation.
- **Implementation evidence:** continuous workload identity and aggregate
  throughput/TTFT prediction/comparison implemented; see
  `R10_5_OPTIMIZATION_2026-12-09.md`.
- **Blockers/limits:** host/VRAM/KV/I/O/queue targets remain without complete
  continuous evidence coverage.
- **References:** R10 `SUBSYSTEM_CONTRACTS.md`.

### R10-F-02 — Prediction intervals and calibration

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Add calibrated intervals, coverage reporting and
  conformal-style abstention where assumptions hold.
- **Rationale:** Point predictions overstate confidence.
- **Scope:** calibration/validation. Out: guarantees under untested shift.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-01, PERF-FUT-05.
- **Acceptance:** coverage measured on held-out local evidence; assumptions and
  invalidation conditions stated.
- **Evidence required:** repeated-run calibration report.
- **Implementation evidence:** existing predictor intervals/confidence were
  used and interval coverage recorded. R10.6 added conservative bias correction
  after 3 observations; in the fourth cycle throughput raw 43.13→corrected
  46.14 tok/s vs observed 48.29 (raw error 10.68%, corrected ~4.45%). No formal
  conformal calibration was implemented.
- **Blockers/limits:** sample count; candidate-specific bias.
- **References:** conformal prediction.

### R10-F-03 — Staleness, compatibility, extrapolation and abstention

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Reject stale/incompatible evidence, classify extrapolation
  and abstain when the target is outside the validated envelope.
- **Rationale:** Reusing evidence across backends/devices is unsafe.
- **Scope:** evidence filtering and abstention. Out: universal transfer.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-01/02, PERF-FUT-02/12.
- **Acceptance:** stale/incompatible evidence never authorizes; abstention is
  visible and testable.
- **Evidence required:** invalidation matrix.
- **Implementation evidence:** continuous dimensions are part of the existing
  identity `context_key`; incompatible workload scopes do not pool exact
  evidence. Missing evidence yields a tested abstention that survives
  `PredictionComparison` rather than becoming a numeric guess.
- **Blockers/limits:** metadata gaps.
- **References:** R2 identity.

### R10-F-04 — Prediction-versus-observation error tracking

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Record predicted/observed values per plan/action with error,
  interval coverage and bias; feed calibration without unbounded retention.
- **Rationale:** Predictions must improve from real execution.
- **Scope:** feedback records and reports. Out: silent model retraining.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-01/02, H-10.
- **Acceptance:** error distributions per metric/identity; stale records pruned.
- **Evidence required:** real run comparison.
- **Implementation evidence:** raw/corrected predictions and observations are
  persisted. R10.7 chronological validation (3 train/3 validate) measured
  throughput MAE 3.215→2.802 (MAPE 6.63%→5.93%) and TTFT MAE 20.32M→11.50M ns
  (MAPE 14.41%→8.16%); interval coverage 100%/66.6%.
- **Blockers/limits:** observation granularity; bounded retention.
- **References:** R5 observe/reconcile.

### R10-F-05 — Bounded online calibration

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.6
- **Description:** Optionally recalibrate from local observations within an
  explicit budget, respecting compatibility and quality gates.
- **Rationale:** Evidence freshness without hidden background work.
- **Scope:** opt-in calibration loop. Out: daemon or uncontrolled experiments.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-02/04, G-03.
- **Acceptance:** budget enforced; no production change without policy; results
  persisted with provenance.
- **Evidence required:** calibration experiment.
- **Blockers/limits:** user opt-in.
- **References:** PERF-FUT-09.

### R10-F-06 — Prediction-driven global planning

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Use predictions as proposal inputs and candidate scores, with
  confidence weighting and abstention, never as proof of feasibility.
- **Rationale:** Prediction should improve arbitration, not bypass constraints.
- **Scope:** planner integration. Out: prediction-only admission.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-01..04, H-05.
- **Acceptance:** low-confidence predictions cannot authorize; hard constraints
  still dominate.
- **Evidence required:** A/B planner comparison.
- **Implementation evidence:** R10.7 GEP arbitration consumes proposal
  confidence/evidence and abstains at promotion when confidence is below the
  threshold; raw/corrected predictions are recorded before execution. The GEP
  runs at experiment/promotion boundaries, not per iteration.
- **Blockers/limits:** calibration; confidence thresholds.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-F-07 — Multi-device and cross-model evidence identity

- **Status:** planned
- **Priority:** P2
- **Phase:** R10.6
- **Description:** Scope evidence per device topology, model family and backend;
  prevent leakage between incompatible identities.
- **Rationale:** Multi-device and cross-model prediction require distinct
  records.
- **Scope:** identity/compatibility. Out: one universal dataset.
- **Ownership:** RAMforge runtime.
- **Dependencies:** F-03, PERF-FUT-04, B-04.
- **Acceptance:** no cross-device/model authorization without compatibility.
- **Evidence required:** multi-device/multi-model evidence.
- **Blockers/limits:** hardware/models.
- **References:** PERF-FUT-04.

## R10-G — Controlled Self-Optimization

### R10-G-01 — Observe and diagnose

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Turn execution observations into a bounded diagnosis:
  bottleneck, prediction error, resource pressure, quality change, failure.
- **Rationale:** Adaptation without diagnosis is arbitrary.
- **Scope:** diagnosis pipeline. Out: autonomous code changes.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-05, F-04.
- **Acceptance:** diagnosis cites evidence and confidence; unknown stays unknown.
- **Evidence required:** diagnosis fixtures/real runs.
- **Implementation evidence:** optimization records include raw/corrected
  prediction error, quality, hard constraints, Pareto status, throughput/TTFT/
  p95/memory deltas, interaction effects, regression signals and rejection
  rationale.
- **Blockers/limits:** observability and candidate-specific bias diagnosis.
- **References:** R5 observe/reconcile.

### R10-G-02 — Bounded alternative generation

- **Status:** validated
- **Priority:** P2
- **Phase:** R10.6
- **Description:** Generate a bounded, explainable set of alternative strategies
  from existing planners; no unbounded search or generic agent.
- **Rationale:** Optimization needs alternatives but must stay controllable.
- **Scope:** portfolio generation. Out: exhaustive configuration sweeps.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-01, H-02.
- **Acceptance:** alternatives are feasible candidates with expected effects;
  cap enforced.
- **Evidence required:** portfolio fixtures.
- **Implementation evidence:** typed descriptors for prefill, batch and active
  limits; deterministic single- and pairwise candidates; deduplication and
  rejected-candidate suppression; real prefill×active interaction experiment
  detected a +10.56% super-additive effect. Scope is three parameters and one
  pairwise interaction per experiment; no exhaustive search.
- **Blockers/limits:** multi-step search and learned interaction models remain.
- **References:** R5 adaptive candidates.

### R10-G-03 — Experiment policy and budgets

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Define opt-in experiments with time/bytes/count/concurrency
  limits, baseline, stopping rule and cleanup.
- **Rationale:** Uncontrolled experimentation is forbidden.
- **Scope:** experiment lifecycle. Out: background experimentation by default.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-07, G-02.
- **Acceptance:** no experiment without a budget; abort/cleanup works; results
  bounded.
- **Evidence required:** budget enforcement tests.
- **Implementation evidence:** explicit trial count, improvement/p95/memory
  constraints, bounded experiment/version/rollback history, cooldown guards,
  rejected-candidate memory and explicit `--confirm`; no background work.
- **Blockers/limits:** no abort/cleanup for a running experiment.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-G-04 — Baseline selection and statistical comparison

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Select a compatible baseline, repeat measurements, report
  medians/dispersion/intervals and avoid single-run promotion.
- **Rationale:** Noise can masquerade as improvement.
- **Scope:** statistics and baseline policy. Out: universal benchmarks.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-03, QUAL-012.
- **Acceptance:** sample sufficiency; confidence intervals; no promotion from
  incompatible/noisy evidence.
- **Evidence required:** repeated A/B runs.
- **Implementation evidence:** repeated trials per config after warmup, medians,
  TTFT, p95, resource peaks and raw values. Interaction runs baseline,
  prefill-only, active-only and combined configs under the same workload.
- **Blockers/limits:** no formal confidence intervals/power analysis.
- **Blockers/limits:** no formal confidence intervals/power analysis.
- **References:** QUAL-012.

### R10-G-05 — Quality and performance gates

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.6
- **Description:** Require quality and performance gates for any promoted
  strategy; a quality failure vetoes performance gain.
- **Rationale:** Optimization must not trade away correctness silently.
- **Scope:** gate composition. Out: semantic equivalence from lexical checks.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-04, VAL-06, QUAL-010.
- **Acceptance:** no promotion without scope-compatible quality evidence.
- **Evidence required:** baseline/candidate quality report.
- **Implementation evidence:** a candidate with +14.6% throughput and p95
  improvement was rejected because greedy outputs changed (6/9 exact; token
  agreement 79.16%). A different candidate with +17.0% throughput and exact
  outputs was promoted. Scope: SmolLM2-135M, 3 trials.
- **Blockers/limits:** lexical quality only; no semantic equivalence.
- **References:** R10 `VALIDATION_STRATEGY.md`.

### R10-G-06 — Authorization, promotion and rollback

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Class C authorization for persistent promotion; retain
  last-known-good; rollback with its own audit.
- **Rationale:** Persistent changes require user control.
- **Scope:** promotion/rollback. Out: silent default changes.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-05, FND-07/08.
- **Acceptance:** promotion confirmed; rollback restores a valid baseline;
  audit complete.
- **Evidence required:** promotion/rollback test.
- **Implementation evidence:** versioned promotion retains parent/config/quality
  and is applied by workload-scoped `--use-promoted`; verified rollback prepares
  the parent, executes a real verification session and confirms the observed
  config. R10.7 added policy-controlled automatic recovery: contention-induced
  regression → GEP recovery arbitration → controller rollback → observed config
  16 → verified → cooldown. Scope: explicit monitor-driven recovery, not a
  background daemon.
- **Blockers/limits:** automatic regression-triggered rollback remains.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-G-07 — Hysteresis, cooldowns and oscillation prevention

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Require a margin over noise, minimum dwell time, revision
  caps and flip-flop detection before changing strategy.
- **Rationale:** Adaptive systems can oscillate.
- **Scope:** stability controls. Out: literal TCP implementation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-04/06, H-08.
- **Acceptance:** oscillation fixtures are blocked; decisions explain hysteresis.
- **Evidence required:** repeated workload trace.
- **Implementation evidence:** prefill adaptation uses bounds/hysteresis;
  optimization adds experiment/promotion/rollback cooldowns, rejected-candidate
  suppression, regression signals and bounded history. R10.7 automatic
  recovery enforces a configurable cooldown and max-recovery count; a repeat
  monitor regression returned `cooldown`.
- **Blockers/limits:** no automatic flip-flop detector or sustained-window
  regression rollback.
- **References:** RFC 5681 analogy.

### R10-G-08 — Decision provenance and strategy evidence

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Persist strategy portfolio, experiments, decisions,
  authorization, outcome and rollback with bounded retention.
- **Rationale:** Reproducibility and audit.
- **Scope:** persistence. Out: unbounded history.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-10, G-06.
- **Acceptance:** round-trip; retention; no orphan evidence.
- **Evidence required:** persistence tests.
- **Implementation evidence:** experiments, versioned configs, parent links,
  corrections, rejected candidates, regression signals and rollback records are
  persisted with bounded history and round-trip tests. Promotion/rollback
  provenance is retained.
- **Blockers/limits:** authorization audit is CLI confirmation, not a full
  signed autonomy chain.
- **References:** R2 store.

### R10-G-09 — Repeated failure handling

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.6
- **Description:** Disable a repeatedly failing strategy, back off, require
  authorization to retry and preserve the failure evidence.
- **Rationale:** Retry loops waste resources and can destabilize execution.
- **Scope:** failure policy. Out: infinite retries.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-06/07, VAL-09.
- **Acceptance:** bounded attempts; permanent failure visible; no retry storm.
- **Evidence required:** fault injection.
- **Implementation evidence:** rejected candidates are suppressed until new
  evidence, regression signals and recovery journal are persisted, automatic
  recovery is cooldown/limit bounded, and failed recovery remains visible. No
  full strategy-disable/backoff state machine for every subsystem yet.
- **Blockers/limits:** repeated-failure strategy suppression.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-G-10 — Reproducible improvement demonstration

- **Status:** validated
- **Priority:** P2
- **Phase:** R10.6
- **Description:** Demonstrate at least one strategy improvement against a
  baseline with repeated runs, quality preservation and resource bounds.
- **Rationale:** The loop is only useful if it improves behavior.
- **Scope:** end-to-end experiment. Out: universal performance claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-01..09.
- **Acceptance:** reproducible improvement or documented negative result.
- **Evidence required:** raw runs and statistics.
- **Implementation evidence:** SmolLM2-135M, single long prompt, 3 trials per
  side: 10.621→12.428 tok/s (+17.0%), TTFT 682.64→574.75 ms, p95
  753.15→643.63 ms, exact greedy outputs, promotion persisted and later applied.
  A second faster candidate was correctly rejected for quality. Scope is narrow
  and is not a universal performance claim.
- **Blockers/limits:** workload/time; no multi-model reproduction yet.
- **References:** VAL-08.

## R10-VAL — End-to-End Validation

### R10-VAL-01 — Gate 1 global planning

- **Status:** planned
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Prove multiple planners contribute to one deterministic,
  explainable global decision.
- **Rationale:** The planner is the architectural core.
- **Scope:** shadow/integration. Out: execution authority.
- **Ownership:** RAMforge runtime.
- **Dependencies:** H-01..07.
- **Acceptance:** conflict/abstention/determinism fixtures pass.
- **Evidence required:** plan snapshots and timing.
- **Blockers/limits:** planner implementation.
- **References:** VALIDATION_STRATEGY Gate 1.

### R10-VAL-02 — Gate 2 resource correctness

- **Status:** planned
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Prove reservations, ownership, accounting and release match
  observed native state under success/failure/cancellation.
- **Rationale:** Resource bugs are safety bugs.
- **Scope:** integration. Out: hidden buffers.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-01/02/08.
- **Acceptance:** no leak/double count; mismatch reported.
- **Evidence required:** ledger/native reconciliation.
- **Blockers/limits:** observation granularity.
- **References:** Gate 2.

### R10-VAL-03 — Gate 3 dynamic execution

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Prove arrivals/completions/removals preserve outputs, KV
  isolation and terminal state.
- **Rationale:** Dynamic scheduling is only useful if safe.
- **Scope:** real CPU integration. Out: mid-graph preemption.
- **Ownership:** RAMforge runtime.
- **Dependencies:** E-01..03/05/06.
- **Acceptance:** identity/isolation/limits/cleanup pass.
- **Evidence required:** batch traces and outputs.
- **Blockers/limits:** none for boundary scheduling.
- **References:** Gate 3.

### R10-VAL-04 — Gate 4 I/O and compute integration

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Prove real model inference separates and coordinates read,
  transfer, wait and compute.
- **Rationale:** Synthetic consumers are not proof.
- **Scope:** real model. Out: async-return claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** D-01/02/08.
- **Acceptance:** phase evidence and measured effect or negative result.
- **Evidence required:** raw traces.
- **Implementation evidence:** `io overlap-model --json` records serial and
  overlapped wall time, per-side busy time, read bytes, logical tensor bytes,
  per-layer intersected windows and output equality for a real model token.
- **Blockers/limits:** legacy CPU only; ForgeCore streaming/transfer traces
  remain unavailable.
- **References:** Gate 4.

### R10-VAL-05 — Gate 5 heterogeneous execution

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Compare multi-device against single-device/CPU fairly.
- **Rationale:** Multi-GPU must prove benefit.
- **Scope:** hardware-gated. Out: simulation.
- **Ownership:** RAMforge + hardware.
- **Dependencies:** B-02/05/07.
- **Acceptance:** repeated measured comparison; explicit failure/fallback.
- **Evidence required:** multi-device runs.
- **Blockers/limits:** no second discrete GPU.
- **References:** Gate 5.

### R10-VAL-06 — Gate 6 quality preservation

- **Status:** planned
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Prove no quality-regressing strategy can be promoted.
- **Rationale:** Quality is a gate, not a footnote.
- **Scope:** integration. Out: lexical equivalence as semantic proof.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-05, QUAL-010.
- **Acceptance:** negative control blocked; unknown evidence blocks promotion.
- **Evidence required:** quality reports.
- **Blockers/limits:** evaluator coverage.
- **References:** Gate 6.

### R10-VAL-07 — Gate 7 controlled autonomy

- **Status:** planned
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Prove A/B/C/D enforcement, budget limits and auditability.
- **Rationale:** Autonomy without control is unsafe.
- **Scope:** integration/audit. Out: unrestricted automation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-07, G-06.
- **Acceptance:** no C without confirmation; D refused; no silent expansion.
- **Evidence required:** policy/audit tests.
- **Blockers/limits:** user defaults.
- **References:** Gate 7.

### R10-VAL-08 — Gate 8 self-optimization

- **Status:** planned
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Prove a reproducible improvement with quality/resource gates.
- **Rationale:** The loop needs a result.
- **Scope:** end-to-end. Out: single-run claims.
- **Ownership:** RAMforge runtime.
- **Dependencies:** G-10.
- **Acceptance:** repeated improvement or documented negative.
- **Evidence required:** experiment records.
- **Blockers/limits:** time.
- **References:** Gate 8.

### R10-VAL-09 — Gate 9 failure resilience

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Inject cancellation, timeout, transfer/native failure,
  reservation failure and persistence corruption.
- **Rationale:** Adaptive runtimes fail in complex ways.
- **Scope:** fault injection. Out: unsafe native fault injection.
- **Ownership:** RAMforge runtime.
- **Dependencies:** FND-08, E-08, G-09.
- **Acceptance:** terminal state, release, no cross-request corruption.
- **Evidence required:** injection logs.
- **Implementation evidence:** controller failure/recovery tests, continuous
  sampling/native-step/cancellation/reservation-release/iteration-budget tests,
  real cancellation with a surviving sibling, optimization rejection/abstention,
  and bounded event-queue drops. Ledger and sequence audits close on tested
  paths.
- **Blockers/limits:** safe injection is limited to application-level faults;
  no mid-graph native fault injection.
- **References:** Gate 9.

### R10-VAL-10 — Gate 10 end-to-end orchestration

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Run the three dossier scenarios with multiple subsystems
  collaborating through the global planner.
- **Rationale:** The final proof is a coherent runtime.
- **Scope:** realistic end-to-end. Out: every feature at once.
- **Ownership:** RAMforge runtime.
- **Dependencies:** VAL-01..09.
- **Acceptance:** explainable plan, enforced policy, refused blockers, quality/
  resource evidence.
- **Evidence required:** scenario reports.
- **Implementation evidence:** real continuous scenario: GEP gate → controller
  session → scheduler/admission → real forgeCORE decode → per-request sampling
  → native sequence removal → observation → reconciliation, plus a real
  prediction→experiment→quality→promotion/rejection cycle. Request 2 arrived at
  iteration 2 while request 1 was decoding.
- **Blockers/limits:** GEP gates the session and initial workload; it is not
  re-arbitrated on every iteration. Several Gate 10 scenarios remain planned.
- **References:** EXECUTION_SCENARIOS.

## R10 Legacy Work-Item Registry

These IDs are retained for continuity. They are subordinate to R10-A..H and
must not duplicate their acceptance criteria.

### R10-001 — Advanced dynamic residency

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10
- **Description:** Integrate safe dynamic movement into runtime policy.
- **Rationale:** Long-term adaptive execution.
- **Scope:** integration; out: inventing native movement.
- **Ownership:** RAMforge + forgeCORE.
- **Dependencies:** R8-FUT-07, R9-D, R10-A.
- **Acceptance:** safe, measured migration benefit.
- **Evidence required:** end-to-end dynamic workload.
- **Blockers/limits:** no native relocation API.
- **References:** R10-A.

### R10-002 — Multi-GPU execution and placement

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Multi-GPU inference, placement and transfer.
- **Rationale:** Scale and capacity.
- **Scope:** static and measured; out: unvalidated claims.
- **Ownership:** RAMforge + hardware.
- **Dependencies:** R8-FUT-05/HW-001, R10-B.
- **Acceptance:** real multi-GPU inference and accounting.
- **Evidence required:** hardware measurements.
- **Blockers/limits:** no second discrete GPU.
- **References:** R10-B.

### R10-003 — Real MoE expert-aware execution

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10
- **Description:** Expert-aware execution/residency.
- **Rationale:** Large MoE feasibility.
- **Scope:** real execution; out: synthetic routing.
- **Ownership:** forgeCORE + native.
- **Dependencies:** R8-FUT-06, R10-C.
- **Acceptance:** real routing and expert residency evidence.
- **Evidence required:** real MoE model and native expert API.
- **Blockers/limits:** no native expert movement.
- **References:** R10-C.

### R10-004 — Continuous batching and interruption integration

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10
- **Description:** Integrate R7.next capabilities.
- **Rationale:** Production arrival streams.
- **Scope:** iteration-level and interruption; out: mid-graph mutation claims.
- **Ownership:** RAMforge + forgeCORE.
- **Dependencies:** R7N-001..008, R10-E.
- **Acceptance:** dynamic batch correctness and cancellation.
- **Evidence required:** real dynamic scheduler.
- **Implementation evidence:** real dynamic scheduler and continuous batching
  are implemented (R10-E-01/02/03/05/06). Interruption remains blocked.
- **Blockers/limits:** forgeCORE does not expose a safe arbitrary abort
  contract; CUDA interruption is unavailable.
- **References:** R10-E.

### R10-005 — Advanced I/O scheduling

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Runtime-aware read/transfer/compute scheduling.
- **Rationale:** Storage becomes part of execution.
- **Scope:** measured pipeline; out: synthetic overlap.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R9-C/E, R10-D.
- **Acceptance:** measured overlap and priority/failure behavior.
- **Evidence required:** pipeline benchmark.
- **Blockers/limits:** ForgeCore streaming.
- **References:** R10-D.

### R10-006 — Runtime-aware storage hierarchy and caching

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Cache/policy across NVMe/SSD/HDD/host/device.
- **Rationale:** Model data placement and reuse.
- **Scope:** classification/policy. Out: destructive cache control.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R9-A/C, R8 tiers, R10-D-06.
- **Acceptance:** cache hit/eviction evidence and workload benefit.
- **Evidence required:** storage hierarchy experiments.
- **Blockers/limits:** cache observability.
- **References:** R10-D-06.

### R10-007 — Cross-model/hardware performance intelligence

- **Status:** planned
- **Priority:** P2
- **Phase:** R10
- **Description:** Scale evidence and prediction across models and machines.
- **Rationale:** Persistent intelligence is a core differentiator.
- **Scope:** scoped evidence; out: universal transfer.
- **Ownership:** RAMforge runtime.
- **Dependencies:** PERF-FUT-01..12, R10-F.
- **Acceptance:** compatibility-aware evidence and calibrated uncertainty.
- **Evidence required:** multi-machine dataset.
- **Blockers/limits:** data/hardware.
- **References:** R10-F.

### R10-008 — Workload-aware adaptive execution

- **Status:** partially_implemented
- **Priority:** P3
- **Phase:** R10
- **Description:** Dynamically adapt scheduling, residency, I/O and model
  selection to workload.
- **Rationale:** Unified runtime optimization.
- **Scope:** coordinated adaptation; out: uncontrolled experimentation.
- **Ownership:** RAMforge runtime.
- **Dependencies:** R10-001..007, R10-G/H.
- **Acceptance:** measurable improvement without quality/resource regressions.
- **Evidence required:** end-to-end adaptive runs.
- **Implementation evidence:** R10.7 adds GEP experiment/promotion arbitration,
  priority events, workload-scoped reuse, chronological prediction validation
  and policy-controlled verified recovery. Candidates that improved throughput
  but violated memory/TTFT constraints were rejected by GEP/objectives;
  residency/I/O/model selection remain outside the loop.
- **Blockers/limits:** foundation maturity; prediction feedback and multi-axis
  adaptation are not implemented.
- **References:** R10-G/H.

### R10-H-11 — First-class optimization proposal arbitration

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Represent optimization candidates as first-class GEP
  proposals with feasibility, quality, confidence, resource, conflict and
  objective checks, evaluated at experiment and promotion boundaries.
- **Rationale:** Attaching a GEP plan id to an experiment is not arbitration.
- **Dependencies:** H-04/05/06/09, F-06, G-02.
- **Acceptance:** selected proposal is not applied; conflicts/abstention are
  explicit; feasibility uses reservations and resource requirements.
- **Implementation evidence:** `OptimizationProposal` +
  `UnifiedPlanner::arbitrate_optimization`; real promotion selected at both
  boundaries; +45.42% candidate abstained at promotion on memory; conflicts
  detected. See `R10_7_GEP_RECOVERY_2026-12-10.md`.
- **Blockers/limits:** boundary-level, not per-token; no full GEP proposal
  portfolio yet.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-H-12 — Priority-aware bounded event processing

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Bounded event queue with priority, dedup/coalescing, safe
  boundaries and explicit drop accounting for optimization/recovery events.
- **Rationale:** Optimization events must not crowd out safety events.
- **Dependencies:** H-08, G-11.
- **Acceptance:** safety events survive saturation; drops are counted; safe
  boundaries enforced; tests cover bursts.
- **Implementation evidence:** priority queue and priority-saturation test;
  128-request soak emitted 396/retained 128/dropped 268; optimization events and
  replans persisted.
- **Blockers/limits:** fixed priority mapping; no per-iteration GEP.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-G-11 — Policy-controlled automatic recovery

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.7
- **Description:** Versioned recovery policy, regression evidence, GEP recovery
  arbitration, controller execution, observed-config verification, journal and
  cooldown.
- **Rationale:** R10.6 rollback was explicit only.
- **Dependencies:** G-05/06/07, H-09/11.
- **Acceptance:** authorized regression triggers recovery; unauthorized/
  infeasible recovery rejects; cooldown blocks repeat; failure visible.
- **Implementation evidence:** real monitor regression p95 +54.6% then TTFT
  +45.0% → 2 observations → GEP selected → controller rollback → observed
  prefill 16 → verified; repeat returned cooldown. See R10.7 benchmark JSON.
- **Blockers/limits:** monitor-driven, not a background daemon; demonstrated
  regression was contention-induced.
- **References:** R10 `CONTROLLED_AUTONOMY.md`.

### R10-G-12 — Workload-scoped configuration reuse

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Scope promoted configurations to a workload identity and
  reject incompatible reuse; no silent cross-workload transfer.
- **Rationale:** Configuration optimized for one workload can degrade another.
- **Dependencies:** F-01/03, G-06.
- **Acceptance:** exact-scope reuse works; incompatible reuse is refused with
  explanation; scope survives restart.
- **Implementation evidence:** workload key stored in promoted/versioned config;
  same workload applied 128; different workload refused; ignored real test.
- **Blockers/limits:** exact scope only; no compatible-family transfer.
- **References:** R10 `RESOURCE_MODEL.md`.

### R10-F-08 — Leakage-resistant prediction validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Chronological train/validate split for prediction correction,
  raw vs corrected MAE/MAPE, interval coverage and abstention.
- **Rationale:** Training and validating on the same observations overstates
  accuracy.
- **Dependencies:** F-02/04/06.
- **Acceptance:** no leakage; per-metric error/coverage; insufficient samples
  visible.
- **Implementation evidence:** 3/3 split: throughput MAE 3.215→2.802, MAPE
  6.63%→5.93%; TTFT MAE 20.32M→11.50M ns, MAPE 14.41%→8.16%; coverage
  100%/66.6%; limitations reported.
- **Blockers/limits:** small sample, no significance/universal claim.
- **References:** R10 `VALIDATION_STRATEGY.md`.

### R10-E-10 — Multi-workload isolation and reliability soak

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.7
- **Description:** Validate configuration isolation, mixed-workload fairness,
  resource cleanup and event behavior under repeated real inference.
- **Rationale:** Sequential single-workload tests do not prove isolation.
- **Dependencies:** E-09, G-12.
- **Acceptance:** incompatible reuse refused; real mixed soak with no leaks;
  fairness metrics reported.
- **Implementation evidence:** exact-scope promotion refused on different
  workload; 128-request mixed soak ×2 completed 128/128, ledger/sequences 0,
  priority medians 2007/1501.5/729/0 ms, 396 events/128 retained/268 dropped.
- **Blockers/limits:** bounded soak, not multi-hour; no formal starvation proof.
- **References:** R10 `EXECUTION_SCENARIOS.md`.

### R10-H-13 — Persistent supervisor lifecycle

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.8
- **Description:** Foreground persistent supervisor with explicit lifecycle,
  bounded workload registry, heartbeat, graceful/interrupted shutdown and
  operational state.
- **Rationale:** Session-level orchestration does not provide durable supervision.
- **Dependencies:** H-09/11, G-11.
- **Acceptance:** initialize/supervise/shutdown; multiple workloads isolated;
  state observable; restart distinguishes interruption; tests.
- **Implementation evidence:** `RuntimeSupervisor`, `SupervisorSnapshot`,
  lifecycle tests, real supervisor run (w1 completed, clean shutdown) and
  interrupted run (state recovery-required).
- **Blockers/limits:** foreground only; no system service.
- **References:** R10 `TARGET_ARCHITECTURE.md`.

### R10-H-14 — Durable event journal and conservative recovery

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.8
- **Description:** Checksummed append-only journal, bounded retention, partial
  write/corruption detection, snapshot atomicity and conservative recovery.
- **Rationale:** In-memory events are not crash-safe and uncertain work must not
  be replayed.
- **Dependencies:** H-13, H-08.
- **Acceptance:** events survive restart; partial/corrupt records handled;
  uncertain intent classified; no blind replay; bounded journal.
- **Implementation evidence:** `DurableJournal` line checksums, fsync append,
  temp+rename snapshot, recovery `unknown-outcome`/`RecoveryRequired`,
  `replayed_operations=0`, corrupt journal health counters; tests.
- **Blockers/limits:** single-writer only; no multi-process lock; durability is
  fsync/rename, not a formal crash-consistency proof.
- **References:** R10 `VALIDATION_STRATEGY.md`.

### R10-H-15 — GEP supervision at safe boundaries

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.8
- **Description:** GEP arbitration of workload admission at tick boundaries
  using slots, host/VRAM budgets, priority/weight and quality readiness.
- **Rationale:** Supervision decisions should use the global planner.
- **Dependencies:** H-11, E-11.
- **Acceptance:** real admission decision through GEP; deferrals explained;
  committed operations unchanged; measured planning cost.
- **Implementation evidence:** `UnifiedPlanner::arbitrate_supervision`; weighted
  run admitted high then low, GEP planning ~5.95 µs, decisions persisted.
- **Blockers/limits:** tick/safe-boundary only; no per-token GEP.
- **References:** R10 `GLOBAL_EXECUTION_PLANNER.md`.

### R10-F-09 — Workload compatibility framework

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.8
- **Description:** Exact/compatible-family/weak/incompatible workload scope with
  evidence-backed transfer and abstention.
- **Rationale:** Exact-only scope is safe but limits reuse; unsafe transfer is
  unacceptable.
- **Dependencies:** F-03/08, G-12.
- **Acceptance:** exact reliable; incompatible rejected; family transfer only
  with evidence; abstention otherwise.
- **Implementation evidence:** exact-scope promotion and refusal retained;
  R10.8 supervisor workload identity supports scope but family transfer was not
  enabled because calibration evidence is insufficient.
- **Blockers/limits:** no validated family compatibility metric.
- **References:** R10 `RESOURCE_MODEL.md`.

### R10-E-11 — Weighted supervision fairness

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.8
- **Description:** Weighted workload admission using served-token/weight fair
  score and priority, with observable service shares.
- **Rationale:** Priority-only admission can under-serve low-priority classes.
- **Dependencies:** E-07/10, H-15.
- **Acceptance:** weights affect admission; low-priority progress; metrics.
- **Implementation evidence:** weights low=1/high=4 with one slot admitted high
  first then low; both completed; fairness shares exposed. Service shares equal
  for equal-size whole workloads.
- **Blockers/limits:** admission-level, not token-level weighted service; no
  formal starvation proof.
- **References:** R10 `EXECUTION_SCENARIOS.md`.

### R10-E-12 — Supervisor reliability and observability soak

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.8
- **Description:** Persistent supervisor soak, restart/fault injection,
  journal health, reservation/sequence cleanup and operational CLI.
- **Rationale:** Lifecycle correctness needs repeated real operation.
- **Dependencies:** E-09/10, H-13/14.
- **Acceptance:** repeated soaks no leaks; restart recovery verified; health
  observable; corruption handled.
- **Implementation evidence:** 128/128 requests, 0 failed/rejected, ledger 0,
  sequences 0, 660 iterations, 396 events/128 retained/268 dropped; supervisor
  real execution, clean shutdown, interrupted recovery and corrupt journal health.
- **Blockers/limits:** bounded soak, not multi-hour; no process kill injection
  during a native execute beyond the admitted-before-intent scenario.
- **References:** R10 `VALIDATION_STRATEGY.md`.

### R10-H-16 — Cross-process journal writer ownership

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.9
- **Description:** Exclusive single-writer ownership of the durable journal across
  processes using atomic lock-file creation, writer identity, timeout, contention
  errors, stale-owner detection and graceful release.
- **Rationale:** Two writers appending or compacting one journal can corrupt
  ordering and durability.
- **Dependencies:** H-14.
- **Acceptance:** a second live writer is rejected; stale ownership is reclaimed;
  graceful shutdown releases ownership; lock health is inspectable; read-only
  inspection remains non-mutating.
- **Implementation evidence:** `JournalLock`/`JournalLockStatus`, `supervisor
  journal-lock` and unit tests for second-writer rejection and stale reclaim.
  Process-kill after-intent leaves a stale lock that recovery reclaims.
- **Blockers/limits:** the protocol deliberately enforces a single writer; it does
  not implement concurrent multi-writer append/compaction. Filesystem locks are
  assumed to provide create-new atomicity.
- **References:** R10 `TARGET_ARCHITECTURE.md`; R10_9 report.

### R10-H-17 — Snapshot/journal crash consistency and bounded compaction

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.9
- **Description:** Sequence-bound snapshot and journal protocol with checksummed
  append, atomic snapshot replacement, directory synchronization and compaction
  restricted to records already covered by the durable snapshot.
- **Rationale:** Unbounded journals and unsafe compaction can lose the only
  reconstructable state.
- **Dependencies:** H-14, H-16.
- **Acceptance:** snapshot identifies its sequence; compaction never drops
  uncovered records; partial/corrupt/duplicate/out-of-order records are detected;
  recovery is deterministic or explicitly degraded; bounded growth.
- **Implementation evidence:** `compact_to`/`compact_if_needed`, temp+sync+rename,
  unit tests for snapshot-safe compaction and checksum corruption; process-kill
  after intent and after completion recovered deterministically.
- **Blockers/limits:** not every crash window (snapshot rename, directory sync,
  compaction rename) has a child-process kill test; durability is fsync/rename,
  not a formal proof. Multi-generation snapshot retention is not implemented.
- **References:** R10 `VALIDATION_STRATEGY.md`; R10_9 report.

### R10-H-18 — Authorized and idempotent recovery

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.9
- **Description:** Typed recovery decisions (inspect, restart-from-beginning,
  abandon, require-intervention), stable operation identities, attempt counters,
  duplicate-request detection and refusal to restart when output was exposed.
- **Rationale:** Detecting uncertainty is insufficient; recovery must be useful
  without silently duplicating externally visible output.
- **Dependencies:** H-13, H-14.
- **Acceptance:** uncertain work is never blindly replayed; operation identity
  survives restart; duplicate recovery is rejected; at least one real recovery
  path runs end to end; unsafe recovery is refused; decisions are journaled.
- **Implementation evidence:** `RecoveryMode`, `RecoveryAuthorization`,
  `authorize_recovery`, `WorkloadRecoveryAuthorized` journal records and CLI
  `supervisor recovery-authorize`. Real restart produced `w1:attempt-2` with
  parent `w1:attempt-1`, completed exactly 2 tokens, and a duplicate request was
  rejected. Exposed-output restart is refused.
- **Blockers/limits:** only restart-from-beginning is supported; exact native
  continuation/resume and reconciliation of partially generated output are not
  implemented. Manual and policy authorization are recorded but no autonomous
  policy engine is added.
- **References:** R10 `VALIDATION_STRATEGY.md`; R10_9 report.

### R10-E-13 — Token-level weighted decode service

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.9
- **Description:** Per-request weight with a deterministic decode deficit
  (weight 4 = every iteration, weight 1 = every fourth iteration), retaining the
  existing hard host/VRAM admission budgets, priority semantics and cancellation.
- **Rationale:** Workload admission weights alone do not allocate generated
  service.
- **Dependencies:** E-07/10/11.
- **Acceptance:** weights affect generated service; low-weight requests progress
  under sustained competition; priority remains meaningful; accounting survives
  completion/cancellation; overhead bounded; constraints intact.
- **Implementation evidence:** `DECODE_WEIGHT_SCALE`, `ActiveRequest.decode_deficit`,
  per-request weight in requests/outcomes/reports, and CLI JSON weight parsing.
  Real SmolLM2 run: weight 4 generated 30 tokens while weight 1 generated 9 and 8
  over the same 30-iteration window. 24-request mixed run completed 24/24 with
  low-weight progress, ledger 0 and sequences 0.
- **Blockers/limits:** prefill is not weighted by the same deficit; the policy is
  decode-token-level for the supported continuous scheduler and has no formal
  starvation-freedom proof. Cost units are tokens, not a validated compute-cost
  proxy.
- **References:** R10 `EXECUTION_SCENARIOS.md`; R10_9 report.

### R10-F-10 — Calibrated workload-family compatibility

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.9
- **Description:** Typed exact/compatible-family/weak-similarity/incompatible/
  insufficient-evidence classification with conservative structural matching,
  prompt-size tolerance and evidence-gated transfer permission.
- **Rationale:** Exact-only scope limits reuse, but weak similarity must not
  authorize promotion.
- **Dependencies:** F-03/08, G-12.
- **Acceptance:** exact is always safe; incompatible is rejected; family transfer
  requires real evidence; similarity alone never authorizes; abstention is
  observable.
- **Implementation evidence:** `WorkloadCompatibilityClass`,
  `classify_workload_compatibility`, `transfer_allowed` and CLI
  `supervisor compatibility`. Real checks returned exact, insufficient-evidence,
  compatible-family at 3 observations, and weak-similarity for a materially
  different workload.
- **Blockers/limits:** no calibration dataset was large enough to authorize real
  family transfer in promotion; the classifier is not wired into automatic
  promotion. Evidence-gated abstention is the delivered safe behavior.
- **References:** R10 `RESOURCE_MODEL.md`; R10_9 report.

### R10-E-14 — Process-kill fault injection and extended soak

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.9
- **Description:** Child-process termination at controlled persistence windows,
  restart verification, reservation/sequence leak checks and a 256-request mixed
  soak with weights, priorities and staggered arrivals.
- **Rationale:** In-process errors do not prove crash recovery of persisted state.
- **Dependencies:** H-16/17/18, E-12.
- **Acceptance:** real child kills at persistence boundaries; deterministic
  recovery or explicit degraded state; no duplicate externally visible output;
  no leaks; bounded journal/event growth.
- **Implementation evidence:** `supervisor fault-inject`; real kills at
  `after-intent` and `after-completion`, both exit 137. Recovery classified
  unknown-outcome/terminal-record-found with `replayed_operations=0`. 256/256
  requests completed with ledger 0, sequences 0, event drops bounded; bounded
  queue run rejected 81 offered requests explicitly.
- **Blockers/limits:** not all listed crash windows are exercised (snapshot
  rename, directory sync, compaction rename, mid-native decode). Soak is 12.4 s,
  not multi-hour. No mid-inference process kill with partial output exposure.
- **References:** R10 `VALIDATION_STRATEGY.md`; R10_9 report.

### R10-009 — Supervised supported streaming execution

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.9
- **Description:** Supervisor executes the supported legacy-CPU streaming overlap
  workload through the same lifecycle, admission, journal and outcome path used
  for continuous workloads.
- **Rationale:** R9-C overlap evidence must be reachable from the supervised
  runtime without inventing a second controller.
- **Dependencies:** R9-C, H-13, H-15.
- **Acceptance:** a real supported streaming workload runs under supervision;
  memory budget is enforced; output equality and overlap are required for
  success; cancellation/shutdown remain safe.
- **Implementation evidence:** `execution_kind=streaming-overlap` in
  `WorkloadExecution`, CLI executor branch invoking `io overlap-model`, and real
  supervised run completing with serial 156.1 ms vs overlapped 116.8 ms.
  Standalone 1.5B overlap: 540.8 ms serial vs 396.2 ms overlapped, identical
  hidden state.
- **Blockers/limits:** this is process-level integration of the legacy CPU path,
  not shared-runtime continuous decode overlap. Decode latency under concurrent
  mixed load is not measured; the path bypasses the decoded-layer cache and has
  no cancellation token. ForgeCore/GPU transfer overlap remains unsupported.
- **References:** R9-C evidence; R10_9 report.

### R10-H-19 — Multi-generation snapshot and manifest protocol

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.10
- **Description:** Durable manifest plus bounded snapshot generations, checksum
  verification, previous-generation fallback and deterministic newest-valid load.
- **Rationale:** A single primary snapshot can be lost during replacement.
- **Dependencies:** H-14, H-17.
- **Acceptance:** multiple valid generations; sequence/checksum identity; previous
  generation recoverable until a newer manifest is durable; bounded retention;
  corrupt newest generation falls back; corrupt manifest is explicit.
- **Implementation evidence:** `SnapshotManifest`, `save_snapshot_with_hook`,
  `load_snapshot`, `snapshot_generations`; unit tests for fallback, retention and
  corrupt manifest; real kills after generation, manifest and primary renames all
  recovered with `replayed=0` and zero journal corruption.
- **Blockers/limits:** compaction-rename, journal-sync and manifest-directory
  crash windows are not yet child-killed; no multi-generation journal transaction.
- **References:** R10_10 report; R10 `VALIDATION_STRATEGY.md`.

### R10-H-20 — Durable output provenance and exposure control

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.10
- **Description:** Durable result identity and generated/committed/persisted/
  exposed/acknowledged token state with bounded exposure and acknowledgement.
- **Rationale:** Generated output and externally delivered output are not equal.
- **Dependencies:** H-18.
- **Acceptance:** provenance survives restart; exposure cannot exceed persisted
  output; exposure/acknowledgement are journaled; restart is refused after
  exposure; completed results are immutable in identity.
- **Implementation evidence:** `OutputState`, `OutputProvenance`,
  `record_output_exposure`, `acknowledge_output`, `supervisor provenance`,
  `output-expose`, `output-ack`; real run exposed 2/2 and acknowledged 2/2 while
  over-exposure was rejected.
- **Blockers/limits:** token text is not persisted; caller-disconnect and
  acknowledgement-before-delivery reconciliation are not modeled.
- **References:** R10_10 report.

### R10-H-21 — Explicit rejection of unsupported exact continuation

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.10
- **Description:** A `resume` recovery mode that refuses continuation when no
  durable native checkpoint exists, while preserving restart-from-beginning.
- **Rationale:** Claiming continuation without KV/RNG/session state is unsafe.
- **Dependencies:** H-18, H-20.
- **Acceptance:** resume is explicit; missing checkpoint yields a clear error;
  restart remains safe and auditable.
- **Implementation evidence:** `RecoveryMode::Resume`; real CLI rejection:
  "resume is unsupported: no durable native checkpoint (token history, RNG, KV
  and session state) exists".
- **Blockers/limits:** no checkpoint format or native restore exists.
- **References:** R10_10 report.

### R10-E-15 — Weighted prefill and stage-separated service accounting

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.10
- **Description:** Weighted prefill budget allocation with per-request and
  per-iteration prefill/decode accounting, combined with R10.9 weighted decode.
- **Rationale:** Admission and decode weighting alone do not prevent a large
  prefill from monopolizing iterations.
- **Dependencies:** E-13.
- **Acceptance:** prefill and decode are separate; weights affect prefill service;
  short prompts progress under long-prompt pressure; budgets remain bounded.
- **Implementation evidence:** weighted prefill shares and service ordering;
  real 200-token prompts split 26/6 at weights 4/1; mixed short/long completion at
  iterations 7 and 27; unit tests assert proportional prefill and exact accounting.
- **Blockers/limits:** token counts are not normalized by measured stage cost; no
  deadline policy or formal starvation proof.
- **References:** R10_10 report; R10 `EXECUTION_SCENARIOS.md`.

### R10-E-16 — Seeded randomized fault injection and recovery invariants

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.10
- **Description:** Deterministic window selection from a seed, persisted fault
  metadata and recovery verification across journal/snapshot transitions.
- **Rationale:** Named windows alone do not explore failure combinations.
- **Dependencies:** H-19, E-14.
- **Acceptance:** seeded reproducibility; real child termination; persisted
  metadata; recovery invariants checked; no replay or duplicate terminal state.
- **Implementation evidence:** `fault-inject --window random --seed`; seeds 1/7/42
  selected after-admission, snapshot-after-primary and after-completion, all exit
  137 with `replayed=0` and zero journal corruption.
- **Blockers/limits:** one window per seed; journal sync, compaction rename,
  manifest update and lock release are not injectable yet; invariant checks are
  assertions, not a reusable property harness.
- **References:** R10_10 report.

### R10-E-17 — Extended mixed-workload soak

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.10
- **Description:** 256-request mixed-weight, mixed-priority, variable-output soak
  with bounded queue and leak checks.
- **Rationale:** R10.9 soaked 12.37 s; longer integrated operation is needed.
- **Dependencies:** E-12, E-16.
- **Acceptance:** longer duration; auditable completions/failures; no leaks;
  bounded events; queue/active peaks recorded.
- **Implementation evidence:** 256/256 completed, 5120 tokens, 22.78 s, 224.7
  tok/s, ledger 0, sequences 0, queue peak 222, events 786/646/128/658.
- **Blockers/limits:** still bounded seconds, not multi-hour; no in-soak restart
  storm or compaction pressure test.
- **References:** R10_10 report.

### R10-D-09 — Streaming decode-interference measurement

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.10
- **Description:** Real comparison of continuous decode with and without a
  background legacy-CPU overlap workload.
- **Rationale:** Isolated overlap improvement is insufficient if total decode
  service degrades.
- **Dependencies:** R9-C, R10-009, E-15.
- **Acceptance:** measured throughput/latency interference; no leaks; explicit
  rejection or retention decision.
- **Implementation evidence:** SmolLM2 8×16 tokens: 356.0 → 267.8 tok/s and p50
  179.7 → 239.0 ms with background 1.5B overlap; ledger/sequences zero.
- **Blockers/limits:** process-level CPU contention only; no shared pipeline,
  cancellation token, I/O priority or GPU overlap.
- **References:** R10_10 report; R9-C evidence.

### R10-H-22 — Compaction crash consistency

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.11
- **Description:** Child-process termination at compaction temp creation, temp
  sync, journal rename and directory sync, with restart verification.
- **Rationale:** Snapshot transitions were crash-tested in R10.10; compaction was not.
- **Dependencies:** H-19.
- **Acceptance:** real child kills; pre-rename original journal intact;
  post-rename compacted journal plus durable snapshot reconstruct state; no
  corruption; no replay.
- **Implementation evidence:** `compact_to_with_hook`, four compaction windows,
  real exits 137. Pre-rename runs retained 2 records; post-rename runs retained 0
  while the snapshot preserved the registered workload; recovery replayed 0.
- **Blockers/limits:** journal append/sync, manifest directory sync, lock
  lifecycle and recovery reconciliation are not injectable yet.
- **References:** R10_11 report.

### R10-H-23 — Complete persistence transition fault matrix

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Uniform fault hooks for journal append/sync, snapshot
  serialization/sync, manifest/rename, compaction, lock acquisition/release and
  recovery reconciliation.
- **Rationale:** Remaining transitions still lack actual child-process evidence.
- **Dependencies:** H-22.
- **Acceptance:** every listed transition has a seeded/deterministic kill test and
  invariant report.
- **Implementation evidence:** snapshot and compaction transitions covered;
  before-intent/after-intent/after-execution/after-completion retained.
- **Blockers/limits:** missing hooks for journal sync, manifest directory sync,
  lock release and reconciliation.
- **References:** R10_11 report.

### R10-E-18 — Measured stage-cost estimator

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Separate pure-prefill and pure-decode per-token EWMA costs with
  sample counts and a decode/prefill ratio exposed in observations.
- **Rationale:** Tokens are not equivalent units of compute work.
- **Dependencies:** E-15.
- **Acceptance:** independent stage estimates; sample counts; per-request service
  cost; unknown represented as zero samples; no mixed-iteration double counting.
- **Implementation evidence:** `StageCostEstimate`; real runs measured prefill
  0.98–2.06 µs/token and decode 3.94–4.27 µs/token, ratio 2.06–4.02×; soak
  exposed 47 prefill and 2980 decode samples.
- **Blockers/limits:** pure-stage proxy only; mixed iterations excluded; no
  native per-kernel timing or uncertainty interval.
- **References:** R10_11 report.

### R10-E-19 — Deadline-aware execution

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Best-effort relative deadlines with met/missed/expired/not
  evaluated states and aggregate counters.
- **Rationale:** Deadline behavior must be observable without promising real-time
  guarantees.
- **Dependencies:** E-18.
- **Acceptance:** explicit states; expiration before admission; miss reporting;
  hard budgets unaffected.
- **Implementation evidence:** real 60 s deadline completed as `met`; 0 ms deadline
  expired; `deadline_expired=1`, `deadline_misses=0`.
- **Blockers/limits:** best-effort only; no admission feasibility forecast or
  priority inversion prevention.
- **References:** R10_11 report.

### R10-E-20 — Cost-normalized weighted scheduling

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Use measured stage costs in allocation and supervision scoring.
- **Rationale:** Cost-aware service is more meaningful than token-only service.
- **Dependencies:** E-18, E-15.
- **Acceptance:** weights influence normalized cost service; stage costs affect
  allocation; comparison against R10.10.
- **Implementation evidence:** per-request `service_cost_ns`; supervision fair
  score uses cost when available; weighted prefill 26/6 retained; stage costs
  exposed. Allocation itself still uses weighted tokens/deficit.
- **Blockers/limits:** no cost-normalized deficit/virtual-runtime allocation; no
  formal fairness proof.
- **References:** R10_11 report.

### R10-D-10 — Unified resource-aware streaming pipeline

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.11
- **Description:** A shared streaming pipeline with bounded buffers, ownership,
  cancellation and scheduler integration.
- **Rationale:** Process-level overlap is not shared-runtime execution.
- **Dependencies:** R9-C, R10-009, D-09.
- **Acceptance:** common resource model; cancellation; backpressure; decode-aware
  control; measured benefit.
- **Implementation evidence:** GEP streaming proposals and decode-aware deferral
  are implemented and unit-tested. R10.11 repeated interference measurement:
  process-level 1.5B overlap reduced SmolLM2 throughput 316.3→227.5 tok/s and
  raised p50 202.3→281.3 ms.
- **Blockers/limits:** forgeCORE exposes no verified shared asynchronous
  tensor/IO pipeline or cancellation primitive; no GPU overlap.
- **References:** R10_11 report; R9-C evidence.

### R10-H-24 — GEP-arbitrated recovery and streaming operations

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Typed global operation proposals for recovery and streaming with
  authorization, resource, health, reversibility and backpressure checks.
- **Rationale:** Recovery and pipeline actions must not bypass global arbitration.
- **Dependencies:** H-18, D-10, H-15.
- **Acceptance:** proposals through GEP; controller authorization retained;
  decisions journaled; unsupported operations rejected.
- **Implementation evidence:** `GlobalOperationProposal`/`arbitrate_global_operation`;
  unauthorized restart rejected; restart authorized and journaled as
  `operation_arbitrated`; resume rejected; streaming deferral tests.
- **Blockers/limits:** no separate durable proposal registry; streaming arbitration
  is unit-tested, not exercised under concurrent runtime streaming.
- **References:** R10_11 report.

### R10-E-21 — Coordinated adaptation and conflict detection

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.11
- **Description:** One resource view and conflict-aware arbitration across
  prefill, decode, admission, streaming and optimization parameters.
- **Rationale:** Independent adaptation can overcommit shared resources.
- **Dependencies:** E-14, E-20, H-24.
- **Acceptance:** shared accounting; conflict detection; GEP arbitration; hard
  budgets authoritative.
- **Implementation evidence:** supervisor health, GEP resource checks and
  stage-cost accounting share the same snapshot values.
- **Blockers/limits:** no unified multi-parameter proposal set or conflict matrix.
- **References:** R10_11 report.

### R10-E-22 — Extended fault and soak matrix

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.11
- **Description:** Longer mixed workloads and a broader deterministic/seeded crash
  matrix with invariant checks.
- **Rationale:** Seconds-scale runs do not establish long-duration reliability.
- **Dependencies:** E-16/17, H-23.
- **Acceptance:** longer duration; reproducible seeds; no leaks; explicit limits.
- **Implementation evidence:** 256/256 completed, 5120 tokens, 23.41 s, 218.7 tok/s,
  ledger 0, sequences 0, queue peak 218; compaction and snapshot kills.
- **Blockers/limits:** seconds not hours; no restart storm during load.
- **References:** R10_11 report.

### R10-H-25 — Complete persistence fault matrix

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.12
- **Description:** Child-process termination before/after journal append, after
  journal sync, generation/manifest/primary rename and directory sync, lock
  release and recovery save.
- **Rationale:** Remaining durable transitions lacked crash evidence.
- **Dependencies:** H-22, H-23.
- **Acceptance:** real kills; recovery from each window; journal integrity; no
  replay; bounded state.
- **Implementation evidence:** 12 new windows, all exit 137, journal verify
  corrupt=0 and recovery replayed=0. Journal-after-append leaves 3 records;
  before-append leaves 2; manifest/generation windows load a valid generation;
  lock-release windows recover.
- **Blockers/limits:** recovery crash is covered around save, not every
  reconciliation sub-step; no multi-writer.
- **References:** R10_12 report.

### R10-H-26 — Durable global-operation registry

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.12
- **Description:** Journal-derived operation lifecycle registry with typed states,
  proposal/arbitration/authorization/completion records, terminal immutability
  and duplicate/illegal transition detection.
- **Rationale:** Event history alone is not a durable operation identity.
- **Dependencies:** H-24.
- **Acceptance:** stable IDs; restart reconstruction; no duplicate execution;
  durable decisions; CLI inspection; no second persistence system.
- **Implementation evidence:** `GlobalOperationRegistry` rebuilt from journal
  detail records; recovery authorization records proposed→arbitrated→authorized→
  completed; CLI `operations`/`operation-inspect`; unit tests for terminal
  rewrite, missing proposal, illegal transition and duplicate sequence.
- **Blockers/limits:** registry detail payloads duplicate journal fields; no
  compaction-aware operation snapshot; streaming operations are not executed
  through the registry yet.
- **References:** R10_12 report.

### R10-E-23 — Cost-normalized prefill/decode virtual service

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.12
- **Description:** Measured stage costs drive a shared iteration budget and
  per-request virtual service; decode cost consumes prefill capacity.
- **Rationale:** Token-only allocation ignores stage-cost differences.
- **Dependencies:** E-18, E-20.
- **Acceptance:** actual allocation uses cost; distinct stages; weighted service;
  conservative fallback; comparison against R10.11.
- **Implementation evidence:** `cost_normalized_prefill_budget`, clamped 2:1
  budget ratio, virtual-service ordering; real 4:1 decode run produced 3.74:1
  raw service cost and near-equalized weighted service per request; prefill-heavy
  throughput within ~3% of R10.11 with the clamp.
- **Blockers/limits:** budget ratio is clamped; per-token costs are EWMA proxies;
  no formal fairness proof.
- **References:** R10_12 report.

### R10-E-24 — Stage-cost uncertainty and fallback

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.12
- **Description:** Sample-count uncertainty, stale detection, fallback flag and
  explicit 1:1 token fallback in stage-cost observations.
- **Rationale:** Unknown cost must not be treated as zero or precise.
- **Dependencies:** E-18.
- **Acceptance:** uncertainty exposed; stale flagged; fallback explicit.
- **Implementation evidence:** `StageCostEstimate` uncertainty/stale/fallback;
  real run reported 1111 bps uncertainty for 8 samples; fallback unit test.
- **Blockers/limits:** uncertainty is a sample-count heuristic, not a calibrated
  confidence interval.
- **References:** R10_12 report.

### R10-E-25 — Multi-parameter adaptation conflict arbitration

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.12
- **Description:** Typed adaptation candidates, range/evidence checks, conflict
  graph and combined host/VRAM feasibility.
- **Rationale:** Individually feasible changes may be jointly unsafe.
- **Dependencies:** E-21, H-24.
- **Acceptance:** conflicts detected; combined resources checked; explanations;
  CLI; hard budgets authoritative.
- **Implementation evidence:** `arbitrate_adaptations`, CLI
  `adaptation-check`; real input selected prefill+staging, rejected decode for a
  prefill/decode budget conflict; unit tests for joint infeasibility, conflict
  and stale/low-confidence rejection.
- **Blockers/limits:** not yet wired into automatic scheduler/pipeline adaptation
  or atomic multi-parameter application.
- **References:** R10_12 report.

### R10-D-11 — Streaming capability boundary and durable streaming operations

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.12
- **Description:** Evidence-based decision on shared streaming and durable
  streaming operation lifecycle.
- **Rationale:** R10.11 left streaming process-level with proposal-only GEP.
- **Dependencies:** D-10, H-26.
- **Acceptance:** capability matrix; durable lifecycle for supported path;
  cancellation semantics; resource release.
- **Implementation evidence:** capability audit retained as unavailable for a
  shared forgeCORE asynchronous pipeline; process-level overlap and GEP
  admission/deferral remain. Operation registry can represent streaming
  proposals but the execution path is not yet routed through it.
- **Blockers/limits:** no verified native shared buffer ownership, cancellation
  or async execution; no GPU overlap.
- **References:** R10_12 report.

### R10-E-26 — Extended reliability and estimator stress

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.12
- **Description:** Fault matrix repetition, estimator stress and longer mixed
  soaks.
- **Rationale:** Short single-run evidence is insufficient.
- **Dependencies:** E-22, H-25.
- **Acceptance:** reproducible seeds; invariant checks; longer soak; no leaks.
- **Implementation evidence:** 12-window matrix; cost-normalized runs; new
  operation registry recovery test.
- **Blockers/limits:** no multi-hour run; no randomized repetition of every new
  window; no statistical confidence.
- **References:** R10_12 report.

### R10-H-27 — Atomic multi-parameter adaptation and verified rollback

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.13
- **Description:** Transactional adaptation bundle over a versioned configuration
  document with GEP arbitration, authorization, atomic replace, effective
  readback, bounded rollback and durable operation records.
- **Rationale:** Arbitration without application cannot change the runtime.
- **Dependencies:** E-25, H-26.
- **Acceptance:** feasible apply; joint rejection before mutation; failure rollback
  with readback; unobservable parameters rejected; durable lifecycle.
- **Implementation evidence:** `AdaptationBundle`/`execute_adaptation`/`ConfigStore`;
  real CLI applied version 1, rejected a prefill+decode bundle, rolled back an
  injected failure to the baseline and recorded completed/rejected/failed
  operations.
- **Blockers/limits:** file-level transaction, not hardware atomicity; not yet
  wired to live scheduler/pipeline fields beyond the config document.
- **References:** R10_13 report.

### R10-H-28 — Compacted global-operation registry snapshot

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.13
- **Description:** Materialized registry projection with schema, journal sequence
  boundary, checksum, atomic write and journal-tail replay.
- **Rationale:** Full-journal registry reconstruction does not scale.
- **Dependencies:** H-26.
- **Acceptance:** snapshot round-trip; corrupt checksum explicit; journal-tail
  replay; CLI generation/sequence/reconstruction diagnostics.
- **Implementation evidence:** `OperationRegistrySnapshot`, save/load,
  `from_snapshot_and_journal`, CLI `operations-snapshot`; real snapshot sequence
  10 with 3 operations, zero tail replay and corrupt-snapshot fallback.
- **Blockers/limits:** single snapshot file plus manifest; no multi-generation
  retention or process-kill snapshot matrix.
- **References:** R10_13 report.

### R10-E-27 — Robust stage-cost estimator

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.13
- **Description:** Bounded median/MAD/drift estimator with EWMA provenance and
  explicit fallback, feeding cost-normalized stage budgeting.
- **Rationale:** Sample-count uncertainty is not calibrated dispersion.
- **Dependencies:** E-23, E-24.
- **Acceptance:** outlier resistance; dispersion/drift exposed; fallback; scheduler
  integration.
- **Implementation evidence:** 64-sample windows, robust median/MAD; real soak
  prefill 1.316 µs (MAD 608 bps) and decode 2.287 µs (MAD 480 bps); unit outlier
  test.
- **Blockers/limits:** uncertainty is dispersion-based, not a calibrated interval;
  no long-run drift campaign.
- **References:** R10_13 report.

### R10-H-29 — Durable streaming operation lifecycle

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.13
- **Description:** Supported streaming executions pass through GEP streaming
  admission and the operation registry.
- **Rationale:** Streaming must share the durable operation lifecycle.
- **Dependencies:** H-24, D-11.
- **Acceptance:** proposed/arbitrated/authorized/completed records; resource and
  decode checks; honest cancellation limits.
- **Implementation evidence:** supervisor records `streaming_admit` operation and
  real streaming run yields a completed registry entry.
- **Blockers/limits:** process-level execution only; no native cancellation or
  shared buffer ownership.
- **References:** R10_13 report.

### R10-E-28 — Restart storms and longer mixed soak

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.13
- **Description:** Repeated crash/recover/authorize/execute cycles and a longer
  mixed weighted soak with registry growth.
- **Rationale:** Single short runs do not establish restart stability.
- **Dependencies:** H-25, E-26.
- **Acceptance:** no duplicate execution, registry integrity, no leaks, duration
  and failures reported.
- **Implementation evidence:** 10 cycles all served exactly 2 tokens, 10 completed
  operations, journal 190, no problems; 43.15 s soak 256/256, 13,280 tokens,
  ledger/sequences zero.
- **Blockers/limits:** 43 s not tens of minutes; no long-run estimator drift or
  adaptation campaign.
- **References:** R10_13 report.

### R10-D-12 — Shared native streaming capability

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.13
- **Description:** Shared asynchronous buffer/cancellation pipeline inside
  continuous decode.
- **Rationale:** Process-level overlap is not shared-runtime execution.
- **Dependencies:** D-11.
- **Acceptance:** verified bounded ownership, cancellation and decode-aware
  backpressure with measured benefit.
- **Implementation evidence:** capability audit found no exposed verified shared
  async pipeline or cancellation primitive; no forgeCORE change was justified.
- **Blockers/limits:** missing safe native abstraction; protected native state
  must remain unchanged.
- **References:** R10_13 report.

### R10-H-30 — Versioned live runtime configuration

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.14
- **Description:** A versioned config document loaded at execution start, applied to
  the continuous scheduler, reported with each execution and immutable in flight.
- **Rationale:** A persisted JSON bundle is insufficient if the scheduler ignores it.
- **Dependencies:** H-27.
- **Acceptance:** config values govern live scheduler; version attributed to run;
  in-flight run retains original version; subsequent run uses new version;
  rollback reflected in later execution.
- **Implementation evidence:** `--runtime-config` overrides scheduler policy,
  active/batch/prefill limits; version 1 (`active=2,prefill=64`) applied, an
  in-flight 24-request session still reported v1 while v2 was applied, and the
  next session reported v2 (`prefill=32`).
- **Blockers/limits:** config applies at execution start; mid-session live mutation
  is intentionally rejected (immutable per-execution config).
- **References:** R10_14 report.

### R10-H-31 — Multi-generation operation-registry snapshots

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.14
- **Description:** Generation files plus a manifest with current/previous
  generation, checksum and journal boundary; newest-valid load with previous
  fallback and bounded retention.
- **Rationale:** One snapshot generation cannot survive corruption.
- **Dependencies:** H-28.
- **Acceptance:** multiple generations; corrupt newest falls back; manifest
  validation; journal-tail replay; bounded retention; growth test.
- **Implementation evidence:** generation files and manifest, corrupt-newest
  fallback test, 2,000-operation snapshot/load test (0.23 s test run), real
  registry-fault child exit with fallback to previous generation.
- **Blockers/limits:** retention of 3 generations; no full process-kill matrix at
  every registry transition.
- **References:** R10_14 report.

### R10-E-29 — Empirical predictive-interval calibration

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.14
- **Description:** Stage-cost intervals with chronological empirical coverage,
  error metrics and width/under-over reporting.
- **Rationale:** Dispersion is not calibrated uncertainty.
- **Dependencies:** E-27.
- **Acceptance:** chronological records; coverage/MAE/MAPE; insufficient-evidence
  flag; scheduler response to noisy intervals.
- **Implementation evidence:** 22-record set (coverage 86.36%) plus expanded
  46-record cross-scope set (24 runs, 4 configs, short/long prompts) with
  chronological calibration/validation split (23/23 records): full coverage
  41.30%, MAPE 36.66%, width 49.97%, drift -1034 bps; validation coverage 47.82%,
  MAPE 27.53%, width 45.26%, drift -175 bps. Baselines: zero predictor improvement
  68.99% full / 74.87% validation; mean predictor 30.02% full / 44.36% validation
  (decode worse than mean predictor). Explicit abstention at >5000 bps width:
  validation 3/23 abstentions, MAPE 24.28%, coverage 45.00%. Evidence:
  `docs/handoff/R10_17C6B_CALIBRATION.json`, reproducible
  `scripts/calibrate_stage_costs.sh`.
- **Blockers/limits:** small samples; narrow cross-scope intervals remain below
  formal coverage; no statistical significance claim.
- **References:** R10_14 report, R10_17C6C report.

### R10-E-30 — Sustained soak and live adaptation under load

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.14
- **Description:** Long-running mixed soak with registry growth, config versions
  and repeated sessions; adaptation demonstrated under an in-flight session.
- **Rationale:** Seconds-scale soaks cannot establish long-term stability.
- **Dependencies:** E-28, H-30.
- **Acceptance:** materially longer duration; no leaks; config attribution;
  registry integrity; failure reporting.
- **Implementation evidence:** 26 sequential 256-request sessions over 29.2 min
  (345,040 tokens, 256/256 each, ledger/sequences zero); live config applied while
  a session was in flight without changing its version.
- **Blockers/limits:** actual duration may be limited by workstation/campaign
  execution constraints; no multi-hour single-session run.
- **References:** R10_14 report.

### R10-H-32 — Bounded adaptive feedback loop

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.14
- **Description:** Observe → attribute → update estimator → candidate → GEP →
  apply → evaluate with cooldown/hysteresis.
- **Rationale:** Adaptation must be driven by attributed observations.
- **Dependencies:** E-29, H-30.
- **Acceptance:** no wrong-version attribution; bounded candidates; cooldown;
  abstention; stability.
- **Implementation evidence:** per-execution version/estimator attribution and
  empirical calibration records; no automatic candidate generator was added.
- **Blockers/limits:** feedback remains operator/CLI-driven; automatic
  proposal generation is not implemented.
- **References:** R10_14 report.

### R10-D-13 — Shared native streaming reassessment

- **Status:** blocked
- **Priority:** P2
- **Phase:** R10.14
- **Description:** Reassess forgeCORE/native capabilities for shared streaming and
  cancellation.
- **Rationale:** Avoid faking native capability.
- **Dependencies:** D-12.
- **Acceptance:** capability classification; safe implementation if available.
- **Implementation evidence:** re-audit found no verified exposed async shared
  pipeline/cancellation; no forgeCORE change justified.
- **Blockers/limits:** missing native abstraction; protected native state.
- **References:** R10_14 report.

### R10-H-33 — Safe-boundary live configuration transition

- **Status:** blocked
- **Priority:** P1
- **Phase:** R10.15
- **Description:** Change proven-mutable runtime parameters at an execution boundary
  while preserving active request identity.
- **Rationale:** Execution-start-only config cannot adapt a running session.
- **Dependencies:** H-30.
- **Acceptance:** mutability proof; active-request migration rules; transaction;
  verified rollback; subsequent execution evidence.
- **Implementation evidence:** mutability inventory classifies all current
  parameters as execution-start mutable or unsupported; `validate_live_transition`
  rejects all with explicit reasons.
- **Blockers/limits:** native context/batch/sequence bounds and session config are
  fixed at creation; no safe resize/transition contract exists.
- **References:** R10_15 report.

### R10-H-34 — Parameter mutability inventory and per-request configuration identity

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.15
- **Description:** Conservative mutability classification and durable per-request
  configuration version/identity/policy attribution.
- **Rationale:** Requests must not silently inherit a newer configuration.
- **Dependencies:** H-30.
- **Acceptance:** inventory command; explicit rejection of unsupported live
  changes; every outcome carries version/identity; in-flight immutability.
- **Implementation evidence:** `optimize-continuous mutability`; outcome fields
  `configuration_version`, `configuration_identity`, `request_configuration_version`,
  `policy_version`; real in-flight v1 session while v2 applied.
- **Blockers/limits:** no live transition; identity is session-level, not a
  separately persisted per-request record.
- **References:** R10_15 report.

### R10-H-35 — Bounded autonomous feedback loop

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.15
- **Description:** Evidence/quality/latency/cooldown/rollback-budget gates over
  baseline and candidate execution reports, with optional transactional apply.
- **Rationale:** Autonomous adaptation must be bounded, explainable and durable.
- **Dependencies:** E-29, H-27, H-30.
- **Acceptance:** promote/reject/abstain/cooldown; durable state; cooldown;
  rollback budget; real application; quality/latency protection.
- **Implementation evidence:** real promote (+1536 bps, applied v3), reject
  (latency regression 4347 bps), abstain (single sample), cooldown; operation
  completed.
- **Blockers/limits:** candidate bundle is operator-supplied; no automatic
  candidate search or failure memory beyond cooldown/rollback counters.
- **References:** R10_15 report.

### R10-H-36 — Registry snapshot fault matrix

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.15
- **Description:** Child-process termination across generation, manifest and
  primary write phases with recovery selection.
- **Rationale:** Multi-generation snapshots need failure evidence.
- **Dependencies:** H-31.
- **Acceptance:** real exits; valid generation selected; no replay; no terminal
  mutation; fallback diagnosed.
- **Implementation evidence:** six windows (before/after generation, before/after
  manifest, before/after primary), all exit 137 and recover with a valid generation
  and no problems.
- **Blockers/limits:** retention-cleanup and combined journal+registry faults not
  yet injected.
- **References:** R10_15 report.

### R10-H-37 — Unified runtime diagnostics

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.15
- **Description:** Coherent inspection of configuration version/mutability,
  feedback state, operations, registry health and recovery state.
- **Rationale:** Operators need to distinguish observed, applied and proposed state.
- **Dependencies:** H-34, H-35, H-36.
- **Acceptance:** bounded JSON and human output; no misleading active labels.
- **Implementation evidence:** `mutability`, `feedback`, `operations`,
  `operations-snapshot`, supervisor health/status.
- **Blockers/limits:** no single consolidated `runtime status` view; commands are
  related but separate.
- **References:** R10_15 report.

### R10-E-31 — Multi-hour reliability campaign

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.15
- **Description:** Two-hour sustained operation with adaptation, registry growth
  and controlled failures.
- **Rationale:** 29.2 minutes is insufficient for long-term durability.
- **Dependencies:** E-30, H-35.
- **Acceptance:** actual duration ≥2 h or explicit limiting condition; no leaks;
  degradation analysis.
- **Implementation evidence:** R10.14 had a 29.2-minute 26-session soak; R10.18
  closed the two-hour acceptance with campaign `r1018-1797385571619`: elapsed
  7213 s (target 7200 s), 15 supervised adaptive workload epochs, 1,305/1,305
  completed requests (825 replenished), 327,969 tokens, config versions 1→5,
  two real closed-loop promotions, two supervised transitions, two child-kill
  recoveries with authorized restarts and zero duplicate completions, registry
  snapshot fault fallback, clean journal/operations, zero leaks, stable
  throughput 44.64–46.19 tok/s and flat post-warmup RSS. `endurance verify`
  exited 0 with `reasons=[]`.
- **Blockers/limits:** campaign spans 15 supervised sessions with deliberate
  transitions/fault recovery rather than one uninterrupted native context;
  live continuous-session telemetry remains H-51. Evidence: `R10_18_ENDURANCE_2026-12-16.md`.
- **References:** R10_15 report, R10_18_ENDURANCE_2026-12-16 report.

### R10-H-38 — Session transition contract

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** R10.16
- **Description:** Typed transition from a source configuration/session to a
  target, with new-session adoption, drain-then-restart, migration rejection and
  resource-overlap rejection.
- **Rationale:** Config adoption must not silently change active requests.
- **Dependencies:** H-30, H-33, H-34.
- **Acceptance:** states; strategy; compatibility; request identity preservation;
  resource checks; rollback provenance; real plans.
- **Implementation evidence:** `plan_session_transition` and CLI
  `optimize-continuous transition`; drain, migration-rejection and
  resource-rejection plans produced.
- **Blockers/limits:** drain orchestration is not executed automatically; no KV
  migration.
- **References:** R10_16 report.

### R10-H-39 — Automatic candidate generation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** R10.16
- **Description:** Bounded candidate generation from active config and workload
  signal, failure/cooldown memory, adaptation arbitration and optional apply.
- **Rationale:** Feedback evaluation existed but candidates were operator-supplied.
- **Dependencies:** H-35, H-30.
- **Acceptance:** bounded candidates; memory skip; arbitration; real apply;
  durable operation.
- **Implementation evidence:** `autotune` generated 3 candidates from a real
  256-request report, selected all, applied `active_sequences 2→3` as config v4.
- **Blockers/limits:** heuristic direction; no automatic post-apply evaluation;
  failure memory only by signature/cooldown.
- **References:** R10_16 report.

### R10-H-40 — Cross-subsystem configuration/operation reconciliation

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.16
- **Description:** Compare active configuration version with durable operation
  records; detect config-without-operation and append durable repair operations.
- **Rationale:** A config file can be updated before the operation journal record.
- **Dependencies:** H-27, H-36.
- **Acceptance:** real fault detection; missing-version report; repair via durable
  proposed/arbitrated/authorized/completed records; consistency after repair.
- **Implementation evidence:** `--fault-after-config` child exit 137; reconcile
  reported missing version 1 and inconsistent; repair created records; second
  reconcile consistent with no problems.
- **Blockers/limits:** repair is explicit; no automatic startup reconciliation.
- **References:** R10_16 report.

### R10-H-41 — Unified runtime diagnostics

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** R10.16
- **Description:** Consolidate configuration, mutability, transition, feedback,
  operation and recovery diagnostics.
- **Rationale:** Operators must distinguish planned, applied, observed and
  unsupported state.
- **Dependencies:** H-34/35/38/40.
- **Acceptance:** coherent bounded output; no fabricated active state.
- **Implementation evidence:** `transition`, `autotune`, `reconcile`, `mutability`,
  `feedback`, `operations`, supervisor health.
- **Blockers/limits:** no single `runtime status` aggregation.
- **References:** R10_16 report.

### R10-E-32 — Two-hour sustained reliability

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.16
- **Description:** At least two hours of continuous operation with adaptation,
  registry growth, snapshots and controlled failures.
- **Rationale:** 29.2 minutes is not multi-hour durability.
- **Dependencies:** E-31, H-35, H-40.
- **Acceptance:** actual duration ≥2 h or explicit limiting condition; no leaks;
  degradation analysis.
- **Implementation evidence:** R10.18 campaign `r1018-1797385571619` passed
  `endurance verify` after 7213 s elapsed (target 7200 s): 1,305/1,305 requests
  completed, 825 replenished, zero failures/rejections/cancellations, two real
  closed-loop adaptations promoted (config v1→2 and v3→4, real verification),
  two supervised session transitions (v2→3 and v4→5), two real child-process
  faults (`after-intent`, `after-admission`) recovered as `unknown-outcome` with
  `replayed_operations=0` and authorized restart-from-beginning, registry
  snapshot write fault recovered via fallback, 21 bounded snapshots, 159 journal
  records with zero corrupt/trailing/duplicate/out-of-order, zero active
  operations and no missing versions, final clean supervisor shutdown, all 15
  workload IDs completed once with positive served tokens, zero ledger/sequence
  residues. Throughput 44.64–46.19 tok/s (overall 45.64), latency p50 17.63 s/p95
  34.78 s, queue wait 0, post-warmup RSS stable (~+0.99 MB/h over final 90 min).
- **Blockers/limits:** adaptation occurs at supervised workload boundaries, not
  by in-session native context/KV mutation; live telemetry remains future H-51;
  two hours does not prove absence of all longer-horizon failures. Evidence:
  `R10_18_ENDURANCE_2026-12-16.md`.
- **References:** R10_16 report, R10_18_ENDURANCE_2026-12-16 report.

### R10-H-42 — Drain-boundary admission pause

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Pause new admissions at a chosen continuous iteration boundary,
  finish active work, reject pending arrivals explicitly and reconcile resources.
- **Rationale:** Session transitions need a real drain barrier.
- **Dependencies:** H-38.
- **Acceptance:** boundary pause; active completion; explicit rejections; no
  reservation/sequence leaks; report flag.
- **Implementation evidence:** `drain_at_iteration`; real run completed 1,
  rejected 1 with "admission paused at the drain boundary", ledger/sequences zero;
  real ignored test.
- **Blockers/limits:** session-level barrier only; no supervisor session swap.
- **References:** R10_17 report.

### R10-H-43 — Unified runtime status

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.17
- **Description:** One command aggregating supervisor state/health, active
  configuration, journal health, operation registry generation/problems and
  feedback state.
- **Rationale:** Operators assembled the picture manually.
- **Dependencies:** H-37, H-40.
- **Acceptance:** coherent human/JSON output; real state only; health sections.
- **Implementation evidence:** `supervisor runtime-status`; real invocation
  reported supervisor, config v4, journal, registry and feedback sections.
- **Blockers/limits:** no live session/request-level metrics or GPU telemetry.
- **References:** R10_17 report.

### R10-H-44 — Supervisor-driven drain and session replacement

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Orchestrate admission pause, drain observation, resource
  release, target-session startup, effective verification and admission resume.
- **Rationale:** A drain barrier alone does not swap sessions.
- **Dependencies:** H-38, H-42.
- **Acceptance:** real transition across a running supervisor; failure recovery;
  durable phase records; no request loss.
- **Implementation evidence:** real transition old v3 → new v4; seven fault
  phases (before-pause through after-resume) all recovered with w1/w2 completed
  under v4; admission pause/resume and session generation journaled.
- **Blockers/limits:** workload-granularity replacement; no persistent native
  context/KV migration.
- **References:** R10_17 report.

### R10-H-45 — Automatic post-application evaluation and promotion

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.17
- **Description:** After applying a candidate, run real verification, evaluate,
  and promote/reject/rollback automatically under policy.
- **Rationale:** Feedback still requires explicit reports.
- **Dependencies:** H-35, H-39.
- **Acceptance:** one real verification execution; evidence gates; promotion or
  rollback; durable lifecycle.
- **Implementation evidence:** `auto-cycle` generated three candidates,
  arbitrated, applied active 4→5, ran a real verification session and promoted
  256.53 vs 202.88 tok/s (+2644 bps, config v10); `closed-loop` also rejected and
  rolled back a slower candidate.
- **Blockers/limits:** bounded heuristic candidate directions; no broad search.
- **References:** R10_17 report.

### R10-H-46 — Independent soak harness

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Durable soak experiment with manifest, ownership lock, PID
  verification, detached monitor, periodic checkpoints and start/status/stop/verify.
- **Rationale:** Soak must outlive one agent session.
- **Dependencies:** H-42.
- **Acceptance:** duplicate start rejected; status verifies PID; stop records
  stopped; verify checks duration/integrity; smoke experiment.
- **Implementation evidence:** `ramforge soak start/status/stop/verify/monitor`;
  smoke experiment `soak-1796974244944`, duplicate start rejected, status alive,
  stop recorded. Workload at `docs/handoff/R10_17C4_SOAK_WORKLOAD.json`.
  Duration-targeted replenishment and report-based verification passed the real
  5400 s experiment `soak-1797371260620`.
- **Blockers/limits:** none for harness lifecycle; 7,200 s is optional extended
  validation not required for R10-E-33; live counters are post-run only.
- **References:** R10_17C4 report, R10_17C4_SOAK_90MIN_2026-12-16 report.

### R10-H-47 — Soak harness ownership and monitoring hardening

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Verify experiment ownership by process command line, detect
  identity mismatch/PID reuse, track monitor PID, terminate monitor on stop,
  persist checkpoint sequence and CPU ticks.
- **Rationale:** PID liveness alone is unsafe for a long independent experiment.
- **Dependencies:** H-46.
- **Acceptance:** cmdline match; mismatch state; monitor lifecycle; checkpoint
  metadata; smoke validation.
- **Implementation evidence:** smoke `soak-1796977215912`: running/alive, monitor
  pid, checkpoint seq=2 with RSS/CPU, stop terminated monitor; verify rejects
  stopped short run.
- **Blockers/limits:** request-level counters still post-run only.
- **References:** R10_17C5 report.

### R10-H-48 — Runtime status visibility and provenance extension

- **Status:** validated
- **Priority:** P1
- **Phase:** R10.17
- **Description:** Expose session generation/phase/admission, workload states,
  operation states, observed host memory and explicit unavailable live metrics in
  runtime-status with source, scope, units, semantics and freshness.
- **Rationale:** Operators need truthful integrated state.
- **Dependencies:** H-43.
- **Acceptance:** session/workload/operation visibility; nulls for unsupported
  live values; validation across states.
- **Implementation evidence:** `supervisor runtime-status` reports persisted
  session/workload/output provenance, journal/registry/configuration/feedback
  state, `system_memory` from `/proc/meminfo` (source/scope/units/semantics/
  timestamp), workload logical reservations explicitly marked `logical_estimate`
  (not physical allocation), `metric_provenance` with source/scope/units/
  freshness, and `unsupported_metrics` with status/reason for live requests,
  queue, KV, sequences, GPU VRAM, residency and estimator/prediction; the legacy
  `live_metrics` fields remain explicit nulls. Finalization audit added the
  human `session:` line and cross-state CLI test covering active/draining/
  recovery-required and stopped/clean-shutdown states, operation states, config,
  feedback, host memory, logical reservations and unsupported metric reasons.
- **Blockers/limits:** live scheduler/KV/GPU/residency/estimator feeds are not
  persisted outside a running continuous session; unavailable values remain
  explicitly null and are never inferred from logical reservations. Actual live
  telemetry transport is deferred to future objective R10-H-51.
- **References:** R10_17C5 report, R10_17C6C report, R10_17 finalization audit.

### R10-H-49 — Overnight soak launcher and recovery workflow

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Committed shell entry point over the Rust soak harness with
  detached workload/monitor, list/status/resume/stop/verify/report, exact model
  discovery and artifact layout.
- **Rationale:** The soak experiment must be user-launchable and survive
  terminal/OpenCode closure; the default target is now 5400 s and 7200 s remains
  an optional extended-validation override.
- **Dependencies:** H-46/47.
- **Acceptance:** start prints IDs/commands; duplicate rejected; monitor resume
  without workload restart; stop only owned processes; verify rejects short runs.
- **Implementation evidence:** `scripts/run_overnight_soak.sh`; smoke start
  `soak-1797072257432`, monitor resume pid 612296, stop, verify rejected
  duration_ok=false. C4 endurance follow-up fixed finite-workload premature
  termination with `--duration-seconds` replenishment/drain and report-based
  verification diagnostics; real 5400 s Qwen2.5-1.5B run `soak-1797371260620`
  passed (5424.930 s report wall, 732/732 completed, 476 replenished, drained,
  ledger/sequences zero, reasons=[]). Finalization changed the default launcher
  and CLI target from 7200 s to 5400 s; `SOAK_TARGET_SECONDS=7200` remains
  supported as optional extended validation.
- **Blockers/limits:** 7200 s optional extended validation not performed; live
  counters post-run.
- **References:** R10_17C6 report, R10_17C4_SOAK_90MIN_2026-12-16 report,
  R10_17 finalization audit.

### R10-E-33 — 90-minute continuous soak

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** At least 5400 seconds (90 minutes) of uninterrupted runtime
  operation with mixed workload and activity under controlled request
  replenishment and target-drain; 7200 seconds is retained as optional extended
  validation.
- **Rationale:** The prior 29.2-minute campaign was too short to exercise repeated
  request replenishment and sustained scheduler/reservation/RSS behavior. A
  90-minute uninterrupted soak provides sufficient endurance evidence for the
  engineering objective (2.86 workload-template cycles, sustained CPU/RSS,
  repeated sequence/reservation lifecycle and target-drain verification). The
  former 7,200 s threshold was a time-box rather than a distinct failure signal;
  7,200 s remains optional extended validation for longer-horizon questions
  (thermal/fragmentation/rare drift) and is not a mandatory blocker.
- **Dependencies:** H-42, H-46, H-47, H-49. R10-E-32 remains a separate broader
  R10.16 objective (two hours with adaptation, registry growth, snapshots and
  controlled failures) and is not claimed by this soak.
- **Acceptance:** uninterrupted ≥5400 s or explicit failure; verified clean target
  drain with zero failed/rejected/cancelled requests; ledger bytes and remaining
  sequences zero; no monotonic RSS leak signal; degradation analysis; 7200 s is
  optional extended validation.
- **Implementation evidence:** On 2026-12-16 real Qwen2.5-1.5B Q4_0 run
  `soak-1797371260620` passed `soak verify` (`exit 0`, `duration_ok=true`,
  `integrity_ok=true`, `reasons=[]`): report wall 5424.930 s (target 5400 s +
  24.930 s drain), 732/732 completed (476 replenished, 2.86 template cycles),
  zero failed/rejected/cancelled, `duration_reached=true`, `drained=true`,
  ledger/sequences zero, 183,978 tokens. RSS after startup stayed ~1.02–1.06 GB
  (final 61 alive samples linear slope -24.2 MB/h) with no monotonic growth.
  Measured late-run throughput declined from 32.67–38.12 tok/s (first 60 min) to
  29.32 tok/s (70–80 min) and 23.88 tok/s (80–90 min); cause not attributed
  because host thermal/contention counters were not captured. Raw report is
  committed losslessly compressed (`R10_17C4_SOAK_90MIN_REPORT_2026-12-16.json.gz`,
  SHA-256 after gunzip matches summary) with manifest/checkpoints/verify copies.
- **Blockers/limits:** none for the revised 5400 s criterion; 7200 s extended
  validation not run; late-run throughput degradation was measured but its cause
  was not instrumented; 90 minutes does not prove absence of every long-term
  failure; live request counters remain post-run.
- **References:** R10_17C4_SOAK_90MIN_2026-12-16 report,
  R10_17C4_SOAK_VALIDATION.md, R10_17 finalization audit.

### R10-H-50 — Transition operation reconciliation and optimization interruption recovery

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.17
- **Description:** Session transitions and optimization transactions create durable
  global-operation records with applied_version and pending baseline context;
  closed-loop exposes real child-kill phases across apply, verification,
  decision, rollback and durable outcome; reconcile repairs interrupted
  transactions from the journal alone.
- **Rationale:** Configuration, journal and registry must agree across real
  transitions and interrupted optimization without promoting unverified config.
- **Dependencies:** H-40, H-44, H-45.
- **Acceptance:** transition reconcile consistent; snapshot+tail replay; every
  optimization phase kill detected, recovered to baseline when unverified, and
  no false promotion; combined supervisor/session/config/journal/registry
  recovery preserves provenance and does not replay completed work.
- **Implementation evidence:** transition v4 registry `recorded=[4]`,
  `missing=[]`, problems `[]`; registry-tail test replayed >0; real child-kill
  exit 137 matrix covers `after-apply`, `after-verification`,
  `before-rollback`, `after-rollback`, `after-outcome`: pre-outcome phases leave
  pending authorized operation and false consistency; reconcile repair restores
  baseline configuration at a new version and records recovery; rollback and
  normal rollback reconcile consistent with candidate+rollback applied versions;
  combined test combines supervisor execution, session transition,
  registry snapshot+tail replay, interrupted optimization recovery, supervisor
  recover without workload replay, journal health and runtime-status checks.
- **Blockers/limits:** none for the tested local child-process matrix; no claim of
  hardware-level atomicity or node power-loss durability beyond fsync/rename.
- **References:** R10_17C6B report, R10_17C6C report.

### R10-H-51 — Live continuous-session telemetry transport

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Stream live per-request, queue, KV, sequence, GPU VRAM,
  residency, estimator and prediction telemetry from a running continuous session
  into supervisor status/checkpoints with source, scope, units and freshness.
- **Rationale:** R10.17 closes with truthful explicit nulls/unsupported reasons
  for live metrics; operators still want a real live feed. This requires a
  running-session telemetry transport and device-query integration rather than a
  status-formatting change.
- **Dependencies:** H-48; running continuous-session telemetry transport;
  forgeCORE/device telemetry contract for GPU/residency values.
- **Acceptance:** real observed source for each metric; freshness bounds;
  unsupported values remain explicit when a source is unavailable; logical
  reservations are never presented as observed physical allocations.
- **Evidence required:** integration tests across running, draining, recovery and
  shutdown states plus real device telemetry on supported hardware.
- **Blockers/limits:** cross-process/running-session telemetry transport and
  device-query support are not present; intentionally deferred beyond R10.17.
- **References:** R10_17 finalization audit, R10_17C6C report.

### R10-E-34 — Supervised adaptive endurance scenario

- **Status:** validated
- **Priority:** P0
- **Phase:** R10.18
- **Description:** RAMforge-only supervised adaptive endurance scenario and
  verifier combining continuous mixed workload replenishment, periodic
  supervised transitions and closed-loop adaptations, durable config versions and
  request-level attribution, operation-registry/journal snapshots and
  reconciliation, real child-process fault/restart injection, conservative
  recovery with authorized retry, and durable periodic checkpoints/evidence.
- **Rationale:** Prove that the R10.16/R10.17 supervision, adaptation,
  persistence, recovery and soak capabilities work together over a two-hour
  real-model campaign without expanding native or hardware scope.
- **Dependencies:** R10-E-32, H-31, H-35, H-40, H-42, H-44, H-45, H-46, H-47,
  H-49, H-50.
- **Acceptance:** adaptation and config transitions durable; every request
  correctly attributed; registry/journal/reconciliation clean; real controlled
  faults recovered only through authorized paths with no duplicate execution or
  replay; zero resource/ledger/sequence residues; uninterrupted 7200-second
  campaign verifies; degradation/resource trends documented.
- **Implementation evidence:** New CLI `ramforge endurance run|verify` reusing
  `RuntimeSupervisor`, `ConfigStore`/closed-loop adaptation, durable journal/
  operation registry/snapshots/reconciliation, schedule continuous
  replenishment/drain, fault-inject/recover/recovery-authorize and operations
  snapshot fault hooks. Real Qwen2.5-1.5B Q4_0 smoke (180 s target, verify exit 0)
  and full campaign `r1018-1797385571619` (7213 s elapsed, 15 epochs, 7 events,
  1,305/1,305 requests, 825 replenished, 327,969 tokens, config v1–5, two
  promotions, two transitions, two recovered child-kill faults, registry snapshot
  fault fallback, 21 snapshots, clean journal/operations/shutdown, verify exit 0
  with `reasons=[]`). Focused unit tests validate event planning and per-request
  report attribution/drain checks; ignored real smoke regression test passed in
  62.54 s.
- **Blockers/limits:** adaptation is at supervised workload boundaries, not
  in-session mutation of an active native context/KV; checkpoints carry child
  RSS/CPU/alive and post-session request/latency evidence (live telemetry H-51
  remains future); no claim of longer-horizon or hardware-specific failures
  beyond two hours. Evidence directory `docs/handoff/R10_18_ENDURANCE_2026-12-16/`.
- **References:** `R10_18_ENDURANCE_2026-12-16.md`.

## R10 ordering and phase summary

1. R10.0 foundations (FND-01..08) precede any execution authority.
2. R10.1 shadow planning (H-01..08) precedes controller integration.
3. R10.2 controller/observation (H-09/10, VAL-01/02/07) precedes dynamic
   behavior.
4. R10.3 residency/pipeline (A, D) and R10.4 scheduling (E) may proceed in
   parallel after foundations.
5. R10.5 heterogeneous/MoE (B, C) is hardware/native gated and mostly blocked.
6. R10.6 prediction/self-optimization (F, G) follows controller/observation.
7. R10.7 validation (VAL) runs continuously and closes the milestone.
8. R10.9 persistence/fairness hardening (H-16/17/18, E-13/14, F-10, R10-009)
   follows R10.8 supervision and must not claim multi-writer, exact continuation,
   formal starvation freedom or shared-runtime streaming overlap without evidence.
9. R10.10 integrity consolidation (H-19/20/21, E-15/16/17, D-09) follows R10.9
   and must not claim exact resume, compaction crash consistency, cost-normalized
   fairness or shared-runtime streaming without the stated evidence.
10. R10.11 coordination (H-22/23/24, E-18/19/20/21/22, D-10) adds compaction
    crash tests, measured stage costs, deadlines and GEP recovery/streaming
    arbitration. It must not claim a shared native pipeline or full
    cost-normalized service allocation.
11. R10.12 (H-25/26, E-23/24/25/26, D-11) adds the broader fault matrix, durable
    operation registry, cost-normalized stage budgeting and multi-parameter
    conflict arbitration. It must not claim automatic multi-parameter
    application, shared streaming or statistical significance.
12. R10.13 (H-27/28/29, E-27/28, D-12) adds atomic adaptation, registry snapshots,
    robust stage costs and durable streaming operations. It must not claim
    hardware-level atomicity, calibrated uncertainty or shared native streaming.
13. R10.14 (H-30/31/32, E-29/30, D-13) adds live versioned config, multi-generation
    registry snapshots and empirical interval coverage. It must not claim
    mid-session mutation, formal calibration or shared native streaming.
14. R10.15 (H-33/34/35/36/37, E-31) matures identity, mutability, feedback and
    registry fault coverage. Mid-session native mutation remains unsupported;
    R10.18 later provided the two-hour campaign evidence closing E-31.
15. R10.16 (H-38/39/40/41, E-32) adds transition contracts, automatic candidate
    generation, reconciliation and repair. R10.17 added supervisor drain/
    replacement and R10.18 closed E-32 with the verified 7200-second campaign.
16. R10.17 (H-42/43/44/45/46/47/48/49/50, E-33) adds a drain barrier, unified
    runtime status, supervisor drain/session replacement, automatic
    post-apply evaluation/promotion, an independent overnight soak
    harness/launcher, crash-safe reconciliation/recovery and a verified
    5400-second continuous soak. R10.17 is closed under the revised 5400-second
    criterion; 7200-second extended validation remains optional, and live
    telemetry transport is deferred to R10-H-51.
17. R10.18 (E-34) adds the RAMforge-only `endurance run|verify` supervised
    adaptive campaign harness and a verified 7200-second real-model run closing
    R10-E-31/R10-E-32: durable config transitions and closed-loop adaptations,
    per-request attribution, bounded registry snapshots/reconciliation, real
    child-process fault/restart injection with authorized recovery and zero
    duplicate outcomes, resource cleanup and degradation/resource analysis.
    Adaptation occurs at supervised workload boundaries; native streaming/
    cancellation/migration, GPU/MoE and optional live telemetry remain outside
    R10.18.

No R10 objective may be marked validated from a plan, ledger, interface or
advisory model alone.

---

# 8. Cross-Cutting Runtime and Reliability Objectives

### CORE-FUT-01 — Runtime Resource Invariants

- **Status:** planned
- **Priority:** P0
- **Phase:** Cross-cutting
- **Description:** Invariants for success, failure, cancellation, timeout, panic,
  partial execution and cleanup.
- **Rationale:** Prevent silent leaks/corruption.
- **Dependencies:** R7/R8/R9.
- **Acceptance:** property/invariant tests and failure injection.
- **Evidence required:** audit + tests.
- **Blockers/limits:** complex native failure paths.
- **References:** R7/R8 audits.

### CORE-FUT-02 — Long-Running Runtime Reliability

- **Status:** planned
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Prolonged sessions, repeated load/unload, memory pressure,
  concurrent work and recovery.
- **Rationale:** Local runtime must be stable.
- **Dependencies:** R7X-001, R8-FUT-01.
- **Acceptance:** soak results with bounded memory/evidence.
- **Evidence required:** long run.
- **Blockers/limits:** time.
- **References:** R7/R8.

### CORE-FUT-03 — Capability-Driven Execution

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** Cross-cutting
- **Description:** Discovery→planning→authorization→execution→observed
  completion for every advertised operation.
- **Rationale:** Prevent false capability claims.
- **Dependencies:** R8-003.
- **Acceptance:** no executable path without verified capability.
- **Evidence required:** capability contract tests.
- **Blockers/limits:** incomplete native observability.
- **References:** R8 capability matrix.

### CORE-FUT-04 — Unified Lifecycle and Recovery

- **Status:** planned
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Ownership/recovery across requests, batches, models, KV,
  transitions, transfers and persistence.
- **Rationale:** Consistent failure semantics.
- **Dependencies:** CORE-FUT-01.
- **Acceptance:** documented state machines and recovery tests.
- **Evidence required:** lifecycle audit.
- **Blockers/limits:** no native transaction boundary.
- **References:** R7/R8.

### CORE-FUT-05 — Resource Contention Intelligence

- **Status:** planned
- **Priority:** P2
- **Phase:** Cross-cutting
- **Description:** Contention across CPU/GPU/RAM/VRAM/storage/concurrent work.
- **Rationale:** Local systems are shared and noisy.
- **Dependencies:** PERF-FUT.
- **Acceptance:** measured contention model and adaptive policy.
- **Evidence required:** contention benchmarks.
- **Blockers/limits:** measurement.
- **References:** R1/R2.

### CORE-FUT-06 — Observability and Diagnostics

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Cross-cutting
- **Description:** Explain scheduling, residency, transfer, execution and
  failures without confusing estimates/measurements.
- **Rationale:** Trust and debuggability.
- **Dependencies:** R7/R8.
- **Acceptance:** evidence classes explicit in CLI/JSON.
- **Evidence required:** contract audit.
- **Blockers/limits:** missing native fields.
- **References:** R7/R8 CLI docs.

---

# 9. Performance Intelligence and Adaptive Planning

### PERF-FUT-01 — Multi-machine performance evidence

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Evidence from multiple machines with hardware identity.
- **Rationale:** Generalization.
- **Dependencies:** R2.
- **Acceptance:** compatibility-aware dataset.
- **Evidence required:** multi-machine runs.
- **Blockers/limits:** hardware access.
- **References:** R2.

### PERF-FUT-02 — Cross-hardware compatibility and transfer validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Determine when evidence transfers between GPUs/backends.
- **Rationale:** CPU/CUDA/Vulkan are not interchangeable.
- **Dependencies:** HW objectives.
- **Acceptance:** compatibility model validated.
- **Evidence required:** cross-device comparisons.
- **Blockers/limits:** hardware.
- **References:** R2.

### PERF-FUT-03 — Cross-architecture prediction validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Validate predictors across model families.
- **Rationale:** Avoid Qwen-only conclusions.
- **Dependencies:** model inventory.
- **Acceptance:** error bounds per family.
- **Evidence required:** benchmarks.
- **Blockers/limits:** local models.
- **References:** R2.

### PERF-FUT-04 — Multi-device performance identity

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Identity/evidence for multi-device execution.
- **Rationale:** Multi-GPU needs distinct records.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** no cross-device evidence leakage.
- **Evidence required:** multi-GPU.
- **Blockers/limits:** hardware.
- **References:** R2/R8.

### PERF-FUT-05 — Confidence and uncertainty calibration

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Improve intervals/abstention/coverage.
- **Rationale:** Prediction trust.
- **Dependencies:** R2.
- **Acceptance:** calibrated coverage.
- **Evidence required:** held-out validation.
- **Blockers/limits:** sample count.
- **References:** R2.

### PERF-FUT-06 — Active calibration value-of-information

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Choose calibration measurements by expected information gain.
- **Rationale:** Reduce calibration cost.
- **Dependencies:** PERF-FUT-05.
- **Acceptance:** improved confidence per measurement.
- **Evidence required:** experiments.
- **Blockers/limits:** cost model.
- **References:** R2/R5.

### PERF-FUT-07 — Energy measurement and prediction

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Measure/predict energy when hardware exposes it.
- **Rationale:** Local efficiency.
- **Dependencies:** telemetry.
- **Acceptance:** provenance and accuracy.
- **Evidence required:** power measurements.
- **Blockers/limits:** sensor availability.
- **References:** R1/R2.

### PERF-FUT-08 — Complete latency prediction

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** TTFT, prefill, decode, queueing and end-to-end.
- **Rationale:** User-visible latency.
- **Dependencies:** R7X-005, PERF-FUT-05.
- **Acceptance:** metric-specific intervals.
- **Evidence required:** workload benchmarks.
- **Blockers/limits:** queue dynamics.
- **References:** R2/R7.

### PERF-FUT-09 — Online observation with user-controlled policies

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Explicit opt-in observation/calibration policies.
- **Rationale:** Evidence freshness without hidden behavior.
- **Dependencies:** R2.
- **Acceptance:** no background daemon; policy visible.
- **Evidence required:** policy tests.
- **Blockers/limits:** user controls.
- **References:** R2.

### PERF-FUT-10 — Resource-estimate validation

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Validate model/KV/scratch estimates across architectures.
- **Rationale:** Planning depends on estimates.
- **Dependencies:** R8-FUT-01.
- **Acceptance:** error distributions.
- **Evidence required:** native comparisons.
- **Blockers/limits:** metadata gaps.
- **References:** R4/R6.1/R8.

### PERF-FUT-11 — Workload-aware plan selection

- **Status:** planned
- **Priority:** P2
- **Phase:** R10+
- **Description:** Choose plans by workload, not only peak throughput.
- **Rationale:** Different workloads need different trade-offs.
- **Dependencies:** R5/R7.
- **Acceptance:** workload-conditioned selection.
- **Evidence required:** scenario benchmarks.
- **Blockers/limits:** workload model.
- **References:** R5/R7.

### PERF-FUT-12 — Evidence lifecycle and provenance

- **Status:** planned
- **Priority:** P1
- **Phase:** R10+
- **Description:** Invalidation, freshness, reproducibility and import/export.
- **Rationale:** Persistent intelligence must remain trustworthy.
- **Dependencies:** R2 store.
- **Acceptance:** stale/incompatible evidence never authorizes.
- **Evidence required:** migration/lifecycle tests.
- **Blockers/limits:** none.
- **References:** R2/R6.1.

---

# 10. Advanced Model Storage and Compression

### STORAGE-001 — Lossless model/tensor storage compression

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Reduce disk footprint with exact recoverability.
- **Rationale:** Storage efficiency without quality loss.
- **Dependencies:** model artifact identities.
- **Acceptance:** byte-exact restore and measured load/storage gain.
- **Evidence required:** compression experiments.
- **Blockers/limits:** license/tooling.
- **References:** storage research.

### STORAGE-002 — Quantization and mixed-precision representations

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Storage/representation selection with quality evidence.
- **Rationale:** Memory/bandwidth reduction.
- **Dependencies:** QUAL objectives.
- **Acceptance:** quality-gated representation comparison.
- **Evidence required:** model evaluations.
- **Blockers/limits:** tooling.
- **References:** model engineering.

### STORAGE-003 — Novel low-bit representations

- **Status:** planned
- **Priority:** P3
- **Phase:** Research
- **Description:** Research low-bit formats beyond current GGUF types.
- **Rationale:** Potential efficiency.
- **Dependencies:** STORAGE-002, quality.
- **Acceptance:** reproducible quality/performance study.
- **Evidence required:** prototype + license review.
- **Blockers/limits:** research maturity.
- **References:** research.

### STORAGE-004 — Tensor-aware compression/decompression

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Compression aware of tensor structure and access.
- **Rationale:** Better than opaque file compression.
- **Dependencies:** STORAGE-001.
- **Acceptance:** throughput and load-time gain.
- **Evidence required:** benchmark.
- **Blockers/limits:** format support.
- **References:** storage research.

### STORAGE-005 — Storage-aware representation selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Choose representation by storage/bandwidth/quality.
- **Rationale:** Different devices benefit differently.
- **Dependencies:** STORAGE-001..004.
- **Acceptance:** planner evidence.
- **Evidence required:** device comparison.
- **Blockers/limits:** hardware.
- **References:** storage research.

### STORAGE-006 — Model artifact provenance and integrity

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Future
- **Description:** Stable artifact fingerprints, shard identity, corruption
  detection and provenance.
- **Rationale:** Evidence must bind to exact artifact.
- **Dependencies:** R2 identities.
- **Acceptance:** full artifact identity.
- **Evidence required:** migration/integrity tests.
- **Blockers/limits:** shard hash coverage.
- **References:** R2/R3.

### STORAGE-007 — Compression throughput and quality validation

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Measure decompression overhead, memory and quality.
- **Rationale:** Compression can slow inference.
- **Dependencies:** STORAGE-001..005.
- **Acceptance:** end-to-end evidence.
- **Evidence required:** benchmarks.
- **Blockers/limits:** implementations.
- **References:** storage research.

### STORAGE-008 — Third-party compression license and compatibility gate

- **Status:** planned
- **Priority:** P0
- **Phase:** Future
- **Description:** Audit licenses and compatibility before adopting codecs.
- **Rationale:** MIT project obligations and legal safety.
- **Dependencies:** any proposed implementation.
- **Acceptance:** documented license review.
- **Evidence required:** audit.
- **Blockers/limits:** none.
- **References:** project licensing.

---

# 11. Model Transformation and Engineering Studio

Long-term lifecycle: `Inspect → Transform → Evaluate → Train/Fine-tune → Validate → Deploy`.

### STUDIO-001 — Model inspection and structural analysis

- **Status:** validated
- **Priority:** P2
- **Phase:** Studio foundation
- **Description:** GGUF metadata/tensor/architecture inspection.
- **Rationale:** Basis for transformations.
- **Dependencies:** R1/R3.
- **Acceptance:** deterministic inspection and identity.
- **Evidence:** inspect/profile commands/tests.
- **Blockers/limits:** metadata-poor models.
- **References:** R1/R3.

### STUDIO-002 — Quantization and representation conversion

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Convert models between representations with quality gates.
- **Rationale:** Deployment efficiency.
- **Dependencies:** QUAL objectives.
- **Acceptance:** reproducible artifacts and quality evidence.
- **Evidence required:** conversion + evaluation.
- **Blockers/limits:** external tooling.
- **References:** storage/quality.

### STUDIO-003 — Pruning and structured sparsity

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Prune models with structural validation.
- **Rationale:** Reduce size/compute.
- **Dependencies:** STUDIO-001, QUAL.
- **Acceptance:** artifact integrity and quality gate.
- **Evidence required:** benchmarks.
- **Blockers/limits:** tooling.
- **References:** model engineering.

### STUDIO-004 — Ablation and component-contribution analysis

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Measure component contributions.
- **Rationale:** Understanding transformations.
- **Dependencies:** STUDIO-001.
- **Acceptance:** reproducible ablation methodology.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-005 — Model merging

- **Status:** planned
- **Priority:** P3
- **Phase:** Studio
- **Description:** Merge compatible models with provenance.
- **Rationale:** Model composition.
- **Dependencies:** STUDIO-001, QUAL.
- **Acceptance:** merged artifact + quality report.
- **Evidence required:** evaluation.
- **Blockers/limits:** compatibility.
- **References:** research.

### STUDIO-006 — Distillation workflows

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Integrate distillation with evaluators.
- **Rationale:** Smaller models.
- **Dependencies:** training tooling, QUAL.
- **Acceptance:** reproducible pipeline.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-007 — Fine-tuning and adapters

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Fine-tune/adapters with provenance and evaluation.
- **Rationale:** Customization.
- **Dependencies:** training tooling.
- **Acceptance:** artifact + quality/performance evidence.
- **Evidence required:** experiments.
- **Blockers/limits:** compute.
- **References:** research.

### STUDIO-008 — Behavioral transformations with validation

- **Status:** planned
- **Priority:** P3
- **Phase:** Studio
- **Description:** Abliteration and similar behavioral transformations with
  provenance and explicit behavioral tests.
- **Rationale:** Model behavior engineering.
- **Dependencies:** QUAL, STUDIO-001.
- **Acceptance:** documented method, severe quality/behavior review.
- **Evidence required:** behavioral evaluation.
- **Blockers/limits:** methodology.
- **References:** research.

### STUDIO-009 — Transformation resource planning

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** RAM/VRAM/storage/time planning for transformations.
- **Rationale:** Avoid unsafe jobs.
- **Dependencies:** R8.
- **Acceptance:** estimated vs observed.
- **Evidence required:** workloads.
- **Blockers/limits:** tooling.
- **References:** R8.

### STUDIO-010 — Reproducible model artifact generation

- **Status:** planned
- **Priority:** P2
- **Phase:** Studio
- **Description:** Versioned manifests, hashes, seeds and environment.
- **Rationale:** Reproducibility.
- **Dependencies:** STORAGE-006.
- **Acceptance:** bit-reproducible where possible or documented variance.
- **Evidence required:** rebuild test.
- **Blockers/limits:** nondeterminism.
- **References:** research.

### STUDIO-011 — Integration with mature external tools

- **Status:** planned
- **Priority:** P1
- **Phase:** Studio
- **Description:** Reuse existing training/quantization frameworks rather than
  reimplementing.
- **Rationale:** Engineering efficiency.
- **Dependencies:** license review.
- **Acceptance:** documented integration and ownership.
- **Evidence required:** adapter tests.
- **Blockers/limits:** ecosystem compatibility.
- **References:** research.

---

# 12. Model Quality and Evaluation Intelligence

### QUAL-001 — Multi-prompt evaluation

- **Status:** validated
- **Priority:** P0
- **Phase:** Quality
- **Description:** Grouped multi-prompt evaluation with per-prompt determinism.
- **Rationale:** Single-prompt claims are unsafe.
- **Dependencies:** R3.1/R6.1.
- **Acceptance:** grouped quality evidence.
- **Evidence:** R6.1 quality corpus.
- **Blockers/limits:** small suite.
- **References:** R6.1.

### QUAL-002 — Task-specific evaluation suites

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Scenario/suite-based validation.
- **Rationale:** Task behavior matters.
- **Dependencies:** R3.1.
- **Acceptance:** reusable suites with expected/quality criteria.
- **Evidence:** validation scenarios.
- **Blockers/limits:** task coverage.
- **References:** R3.1.

### QUAL-003 — Semantic and factual quality evaluation

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Move beyond lexical similarity.
- **Rationale:** Token overlap is not correctness.
- **Dependencies:** QUAL-002.
- **Acceptance:** validated evaluator with provenance.
- **Evidence required:** semantic benchmark.
- **Blockers/limits:** local evaluator availability.
- **References:** quality research.

### QUAL-004 — Retrieval and long-context evaluation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Needle/retrieval and long-context tests.
- **Rationale:** Context behavior changes with length.
- **Dependencies:** R6.1.
- **Acceptance:** position-sensitive retrieval suite.
- **Evidence:** R6.1 retrieval results.
- **Blockers/limits:** narrow.
- **References:** R6.1.

### QUAL-005 — Determinism and reproducibility analysis

- **Status:** partially_implemented
- **Priority:** P0
- **Phase:** Quality
- **Description:** repeated-run determinism and seed analysis.
- **Rationale:** Exact gate validity.
- **Dependencies:** R3.1.
- **Acceptance:** per-prompt determinism and variance report.
- **Evidence:** grouped quality.
- **Blockers/limits:** sampling modes.
- **References:** R6.1.

### QUAL-006 — Perplexity and log-probability evaluation

- **Status:** planned
- **Priority:** P2
- **Phase:** Quality
- **Description:** Where native logits support it.
- **Rationale:** Distributional quality signal.
- **Dependencies:** forgeCORE logits.
- **Acceptance:** reproducible metric.
- **Evidence required:** implementation/tests.
- **Blockers/limits:** native API.
- **References:** R2.

### QUAL-007 — Long-output and stop-condition correctness

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Length, EOS, stop tokens and truncation.
- **Rationale:** Current evidence is short.
- **Dependencies:** R7.
- **Acceptance:** long-output suites.
- **Evidence required:** runs.
- **Blockers/limits:** time.
- **References:** R6.1/R7.

### QUAL-008 — Model/backend/quantization comparison

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** Scoped comparison across model/backend/KV.
- **Rationale:** Avoid universal claims.
- **Dependencies:** R6.1.
- **Acceptance:** scoped evidence.
- **Evidence:** R6.1 CPU/CUDA.
- **Blockers/limits:** one model family.
- **References:** R6.1.

### QUAL-009 — Regression detection across transformations

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Baseline promotion/demotion for model transformations.
- **Rationale:** Studio safety.
- **Dependencies:** STUDIO, QUAL-003.
- **Acceptance:** regression block.
- **Evidence required:** transformation suite.
- **Blockers/limits:** evaluator.
- **References:** studio.

### QUAL-010 — Quality/performance trade-off analysis

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Joint reports; no throughput claim without quality.
- **Rationale:** Prevents unsafe optimization.
- **Dependencies:** QUAL-001..009.
- **Acceptance:** trade-off report.
- **Evidence required:** benchmarks.
- **Blockers/limits:** time.
- **References:** R5/R6.1.

### QUAL-011 — Reference datasets and evaluation provenance

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** Local reference sets with licenses/provenance.
- **Rationale:** Reproducibility.
- **Dependencies:** none.
- **Acceptance:** versioned dataset manifest.
- **Evidence required:** dataset audit.
- **Blockers/limits:** no downloads; local assets.
- **References:** validation.

### QUAL-012 — Statistical confidence and repeated-run analysis

- **Status:** planned
- **Priority:** P1
- **Phase:** Quality
- **Description:** medians, dispersion, confidence, sample sufficiency.
- **Rationale:** Avoid single-run conclusions.
- **Dependencies:** QUAL-001.
- **Acceptance:** statistical report.
- **Evidence required:** repeated runs.
- **Blockers/limits:** sample size.
- **References:** R6.1.

### QUAL-013 — User-defined quality policies

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Quality
- **Description:** User thresholds/allow-similar/scenario policies.
- **Rationale:** Safety should be explicit.
- **Dependencies:** R3.1/R6.1.
- **Acceptance:** policy visible and persisted.
- **Evidence:** quality config.
- **Blockers/limits:** policy model narrow.
- **References:** R6.1.

---

# 13. Adaptive Inference Systems

### ADAPT-001 — Adaptive model routing

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Route requests to suitable models.
- **Rationale:** Cost/quality/latency trade-offs.
- **Dependencies:** QUAL, PERF.
- **Acceptance:** measured routing benefit.
- **Evidence required:** multi-model workload.
- **Blockers/limits:** models/evidence.
- **References:** R1/R2.

### ADAPT-002 — Cascaded inference

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** small→large model cascade.
- **Rationale:** Efficiency.
- **Dependencies:** ADAPT-001/003/004.
- **Acceptance:** latency/quality trade-off.
- **Evidence required:** benchmark.
- **Blockers/limits:** quality evaluator.
- **References:** research.

### ADAPT-003 — Small-model-first execution

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Start small, escalate only when needed.
- **Rationale:** Reduce cost.
- **Dependencies:** routing/quality.
- **Acceptance:** measured escalation correctness.
- **Evidence required:** workload.
- **Blockers/limits:** models.
- **References:** research.

### ADAPT-004 — Escalation on insufficient confidence

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Confidence-based escalation.
- **Rationale:** Preserve quality.
- **Dependencies:** QUAL-003, ADAPT-001.
- **Acceptance:** escalation precision/recall evidence.
- **Evidence required:** evaluation.
- **Blockers/limits:** confidence metric.
- **References:** quality research.

### ADAPT-005 — Speculative decoding improvements

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Future
- **Description:** Improve existing draft/target speculative path.
- **Rationale:** Latency.
- **Dependencies:** R5.
- **Acceptance:** end-to-end speedup + output equality.
- **Evidence:** R5 experiments.
- **Blockers/limits:** draft compatibility.
- **References:** R5/speculative.

### ADAPT-006 — Adaptive draft-model selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Choose draft/model/K by evidence.
- **Rationale:** Speculation efficiency.
- **Dependencies:** ADAPT-005, PERF.
- **Acceptance:** measured adaptive benefit.
- **Evidence required:** runs.
- **Blockers/limits:** models.
- **References:** R5.

### ADAPT-007 — Draft/target placement optimization

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Future
- **Description:** Place draft/target across CPU/GPU by evidence.
- **Rationale:** Resource-aware speculation.
- **Dependencies:** R5/R8.
- **Acceptance:** measured placement comparison.
- **Evidence:** R5.
- **Blockers/limits:** residency.
- **References:** R5.

### ADAPT-008 — Conditional execution and early exit

- **Status:** planned
- **Priority:** P3
- **Phase:** Research
- **Description:** Skip computation where safe.
- **Rationale:** Efficiency.
- **Dependencies:** model/native support.
- **Acceptance:** output preservation proof.
- **Evidence required:** research.
- **Blockers/limits:** architecture-specific.
- **References:** research.

### ADAPT-009 — Workload-aware model selection

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Select model by workload/quality/latency.
- **Rationale:** User experience.
- **Dependencies:** ADAPT-001, PERF.
- **Acceptance:** measured improvement.
- **Evidence required:** scenarios.
- **Blockers/limits:** models.
- **References:** research.

### ADAPT-010 — Quality-constrained latency optimization

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Optimize latency under quality constraints.
- **Rationale:** Safe adaptation.
- **Dependencies:** QUAL.
- **Acceptance:** no quality regression.
- **Evidence required:** joint benchmark.
- **Blockers/limits:** metrics.
- **References:** R5/R6.1.

### ADAPT-011 — Multi-model resource coordination

- **Status:** planned
- **Priority:** P2
- **Phase:** Future
- **Description:** Shared memory/residency across models.
- **Rationale:** Multi-model local runtime.
- **Dependencies:** R8/R9.
- **Acceptance:** measured concurrency.
- **Evidence required:** multi-model workload.
- **Blockers/limits:** memory.
- **References:** R8.

---

# 14. Hardware, Backend and Ecosystem Expansion

### HW-001 — Multi-GPU support and validation

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Real multi-GPU execution/placement and validation.
- **Rationale:** Capacity/scale.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** measured multi-GPU runs.
- **Evidence required:** hardware.
- **Blockers/limits:** no local multi-GPU.
- **References:** R5 multi-GPU scaffolding.

### HW-002 — CPU/GPU heterogeneous execution

- **Status:** partially_implemented
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Hybrid layer/CPU/GPU scheduling.
- **Rationale:** Fit larger models.
- **Dependencies:** R5/R8.
- **Acceptance:** measured hybrid baselines.
- **Evidence:** R5/R6.1.
- **Blockers/limits:** native placement.
- **References:** R5.

### HW-003 — Hardware-aware placement and allocation

- **Status:** planned
- **Priority:** P1
- **Phase:** Hardware
- **Description:** Place by capacity/bandwidth/topology.
- **Rationale:** Performance/feasibility.
- **Dependencies:** R8.
- **Acceptance:** measured placement.
- **Evidence required:** benchmarks.
- **Blockers/limits:** topology visibility.
- **References:** R8.

### HW-004 — Additional accelerator backends

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Vulkan/other backends where justified.
- **Rationale:** Hardware coverage.
- **Dependencies:** forgeCORE.
- **Acceptance:** validated capability/performance.
- **Evidence required:** backend tests.
- **Blockers/limits:** toolchain/drivers.
- **References:** R1.

### HW-005 — Runtime capability comparison

- **Status:** partially_implemented
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Compare backend capabilities and performance envelopes.
- **Rationale:** Avoid interchangeable assumptions.
- **Dependencies:** HW-004.
- **Acceptance:** per-backend matrix.
- **Evidence:** R1/R5.
- **Blockers/limits:** coverage.
- **References:** R1.

### HW-006 — Model architecture compatibility expansion

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Expand validated architectures.
- **Rationale:** Generalization.
- **Dependencies:** model inventory.
- **Acceptance:** per-architecture metadata/KV/execution tests.
- **Evidence required:** real models.
- **Blockers/limits:** local models.
- **References:** R3/R6.1.

### HW-007 — Real MoE execution and expert placement

- **Status:** blocked
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Real MoE routing/execution/placement.
- **Rationale:** MoE feasibility.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real routing + residency.
- **Evidence required:** MoE model.
- **Blockers/limits:** native expert APIs.
- **References:** R8-010.

### HW-008 — Device topology and interconnect awareness

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Model NVLink/PCIe/USB/network constraints.
- **Rationale:** Transfer cost.
- **Dependencies:** R8-FUT-05.
- **Acceptance:** topology-aware plans.
- **Evidence required:** measurements.
- **Blockers/limits:** hardware.
- **References:** R8.

### HW-009 — Backend-specific performance envelopes

- **Status:** planned
- **Priority:** P2
- **Phase:** Hardware
- **Description:** Keep CPU/CUDA/Vulkan evidence separate.
- **Rationale:** Compatibility.
- **Dependencies:** PERF.
- **Acceptance:** scoped evidence only.
- **Evidence required:** benchmarks.
- **Blockers/limits:** hardware.
- **References:** R2.

---

# 15. Long-Term Exploratory Research

Exploratory objectives are not committed implementation scope. Promotion requires
a written technical/evidence case.

### RES-001 — Novel model representations

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore new representations beyond GGUF/current quantization.
- **Rationale:** Potential efficiency.
- **Dependencies:** storage/quality.
- **Acceptance:** evidence before promotion.
- **Evidence required:** prototype/study.
- **Blockers/limits:** research.
- **References:** research.

### RES-002 — More efficient out-of-core execution

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Alternative streaming/placement architectures.
- **Rationale:** Reduce I/O overhead.
- **Dependencies:** R9.
- **Acceptance:** measured benefit.
- **Evidence required:** study.
- **Blockers/limits:** R9.
- **References:** R9.

### RES-003 — Memory/bandwidth-aware computation

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Co-design compute with memory movement.
- **Rationale:** Bandwidth is often the limit.
- **Dependencies:** R9.
- **Acceptance:** evidence.
- **Evidence required:** experiments.
- **Blockers/limits:** research.
- **References:** R1.

### RES-004 — Advanced KV compression and reuse

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Beyond current KV formats/reuse.
- **Rationale:** Context efficiency.
- **Dependencies:** R6.1.
- **Acceptance:** quality-gated evidence.
- **Evidence required:** study.
- **Blockers/limits:** native support.
- **References:** R6.1.

### RES-005 — Expert-aware execution

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Routing-aware compute/residency.
- **Rationale:** MoE efficiency.
- **Dependencies:** R8-FUT-06.
- **Acceptance:** real evidence.
- **Evidence required:** study.
- **Blockers/limits:** native.
- **References:** R8.

### RES-006 — Adaptive runtime specialization

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Specialize runtime paths to model/hardware.
- **Rationale:** Performance.
- **Dependencies:** PERF.
- **Acceptance:** measured benefit.
- **Evidence required:** experiments.
- **Blockers/limits:** complexity.
- **References:** R1/R2.

### RES-007 — New scheduling algorithms

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore beyond current policies.
- **Rationale:** Fairness/throughput.
- **Dependencies:** R7-HARDEN.
- **Acceptance:** comparative evidence.
- **Evidence required:** simulation/real runs.
- **Blockers/limits:** R7N.
- **References:** R7.

### RES-008 — Cross-runtime intelligence

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Evidence/model behavior across runtimes.
- **Rationale:** Portability.
- **Dependencies:** PERF/HW.
- **Acceptance:** compatibility model.
- **Evidence required:** multi-runtime study.
- **Blockers/limits:** runtimes.
- **References:** R1/R2.

### RES-009 — Model-architecture-aware optimization

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Optimize by architecture family.
- **Rationale:** Generic assumptions fail.
- **Dependencies:** R3/R6.1.
- **Acceptance:** per-family evidence.
- **Evidence required:** study.
- **Blockers/limits:** models.
- **References:** R3.

### RES-010 — New approaches to low-memory inference

- **Status:** deferred
- **Priority:** P3
- **Phase:** Research
- **Description:** Explore beyond current offload/streaming.
- **Rationale:** Push feasibility.
- **Dependencies:** R9.
- **Acceptance:** evidence before promotion.
- **Evidence required:** prototype.
- **Blockers/limits:** research.
- **References:** R9.

---

# 16. Dependencies, Blockers and Development Ordering

## 16.1 Hard ordering

1. R7-CORE is validated; R7-HARDEN may proceed without native changes.
2. R7-NEXT requires R7N-008 safe native execution-boundary contract.
3. R8-001..009 are the foundation for R8-FUT work.
4. R8-FUT-01/02 (reconciliation and staging accounting) must precede robust
   streaming or admission claims.
5. R8-FUT-03 (native reclamation) is required before claiming recyclable
   capacity.
6. R9-A controlled streaming precedes R9-B out-of-core inference.
7. R9-C coordination and R9-D residency foundations are required for R9-E.
8. R9-E end-to-end validation requires quality evidence.
9. R10.0/R10.1 are implemented for shadow planning; they do not authorize or
   apply actions. R10.2 controller integration follows this campaign.
10. R10 execution authority requires FND-01..08, real reservations,
    observation/reconciliation and explicit authorization.
11. Model Studio transformations require QUAL regression gates.
12. Multi-GPU residency requires HW-001 and R8-FUT-05.
13. Executable MoE requires R8-FUT-06 and native expert visibility.

## 16.2 Blocking dependencies

- Safe dynamic scheduling: forgeCORE/native execution contract.
- In-flight interruption: forgeCORE abort contract; native callback is CPU-only
  and CUDA has no abort registration.
- Native eviction/reclaim: native release API and observation.
- Controlled CPU/GPU out-of-core streaming: forgeCORE provides R12.0 device primitives and R12.2 standalone F32 dense matrices, and R12.4 model-level external paged KV for the documented scope; M3 integrates R14 paged-KV copy/fork/COW and deferred-release completion; M3.2 validates full-sequence multi-token/multi-fork COW execution/lifecycle on Qwen2.5-1.5B/RTX 3050; M3.3 expands compatible real execution to SmolLM2-135M (`llama`) and qwen2moe fixture dtypes with structured compatibility/capacity diagnostics, while Qwen2.5-7B/32B exceed 4 GiB device capacity and MLA/SWA/heterogeneous architectures remain unsupported. M3.4 hardens real-model F16/F32/BF16 execution and checked block/context geometry/capacity boundaries with geometry-aware conservative diagnostics. Model-level dense weight streaming, quantized dense support, quantized KV, mixed placement, async COW scheduling, in-flight kernel cancellation, broader model/hardware validation and performance evidence remain open RAMforge work; the recommended next bounded milestone is R12.4 M4 Dynamic Expert Execution Integration using existing pinned R14 expert APIs (no Dynamic Expert Execution implemented in M3.4).
- Dynamic weight/KV migration: native relocation API.
- Expert movement: native expert allocation/transfer API.
- Multi-GPU: real hardware and per-device capability.
- Full resource reconciliation: native reporting granularity; memory breakdown
  is overlapping and has no per-sequence KV detail.
- Semantic quality: locally available evaluators/data (no unauthorized
  downloads).

## 16.3 Milestone assignment policy

A later milestone is not a dumping ground. If an objective lacks a verified
dependency, keep it `planned`, `blocked`, `deferred` or research rather than
falsely assigning it to R9/R10.

---

# 17. Roadmap Maintenance Rules

1. This file is the single source of truth for RAMforge's development roadmap
   and persistent TODO list.
2. Every new validated requirement, future expectation, discovered limitation
   or accepted engineering idea must be added here.
3. Do not rely on conversation history, model memory or OpenCode context to
   preserve requirements.
4. Every future campaign must read this roadmap before implementation.
5. At campaign start, reconcile relevant objectives against actual code and
   tests.
6. At campaign end, update statuses, evidence, blockers, dependencies and
   implementation references.
7. Never silently remove unfinished objectives.
8. Never mark advisory or theoretical functionality as executable.
9. Keep priorities and milestone ordering meaningful.
10. Consolidate duplicates rather than creating parallel TODO lists.
11. New objectives require stable IDs and acceptance criteria.
12. Completed objectives retain concise validation evidence.
13. Blocked objectives state the exact blocker and unblock condition.
14. Research ideas remain separate from implementation commitments.
15. The roadmap must be understandable by a new contributor without historical
    conversations.

---

# 18. Evidence and Validation References

- R1: `docs/research/R1_RUNTIME_ARCHITECTURE/`
- N0 NemoChonk target characterization: `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/`
- N1 generalized metadata & admission hardening: `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/`
- N2 NemoChonk execution gap analysis & implementation design: `docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/`
- N2-R bounded CPU execution foundations: `docs/research/N2R_BOUNDED_CPU_EXECUTION_FOUNDATIONS_2026-12-22/`
- N2-I provider readiness convergence: `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/`
- M5 bounded CPU runtime safety closure: `docs/research/M5_BOUNDED_CPU_RUNTIME_SAFETY_CLOSURE_2026-12-22/`
- M1–M4 NemoChonk native readiness baseline: `docs/research/M1M4_NEMOCHONK_NATIVE_READINESS_2026-12-22/`
- M1 follow-up N2.2 provider migration tracking: `docs/research/M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/`
- M1 N2.2 provider delivery consumer reassessment: `docs/research/M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/`
- M1 b13531 candidate consumer validation review: `docs/research/M1_B13531_CONSUMER_REVIEW_2026-12-22/`
- M1 N2.3 provider successor consumer review: `docs/research/M1_N2_3_CONSUMER_REVIEW_2026-12-22/`
- M1 N2.3 production pin adoption & native integration: `docs/research/M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/`
- M2-A NemoChonk bounded CPU load & residency validation: `docs/research/M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/`
- M3-A NemoChonk hybrid state semantics & memory accounting: `docs/research/M3A_NEMOCHONK_HYBRID_STATE_SEMANTICS_AND_MEMORY_ACCOUNTING_2026-12-23/`
- M3-B NemoChonk native bring-up & readiness convergence: `docs/research/M3B_NEMOCHONK_NATIVE_BRINGUP_AND_READINESS_CONVERGENCE_2026-12-23/`
- N4 NemoChonk execution readiness & runtime contract convergence + N3 acceptance spec: `docs/research/N4_NEMOCHONK_EXECUTION_READINESS_AND_RUNTIME_CONTRACT_CONVERGENCE_2026-12-23/`
- N3 NemoChonk first bounded CPU inference & runtime validation: `docs/research/N3_NEMOCHONK_FIRST_BOUNDED_INFERENCE_AND_RUNTIME_VALIDATION_2026-12-23/`
- FC-ASYNC-03 bounded transfer pipeline semantics & failure assurance: `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/`
- FC-ASYNC-04 generic bounded CPU capability & first standard-path target inference: `docs/research/FC_ASYNC_04_MOE_RUNTIME_READINESS_AND_FIRST_REAL_INFERENCE_2026-12-23/`
- N3.1 NemoChonk bounded generation, runtime stability and generalized capabilities: `docs/research/N3_1_BOUNDED_GENERATION_RUNTIME_STABILITY_AND_GENERALIZED_CAPABILITIES_2026-12-23/`
- N3.2 sustained execution, runtime resilience and generalized model execution: `docs/research/N3_2_SUSTAINED_EXECUTION_RUNTIME_RESILIENCE_AND_GENERALIZED_MODEL_EXECUTION_2026-12-23/`
- N6.0 CPU validation campaign: `docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/`
- N6.0 bounded session checkpoints, restore and context branching: `docs/research/N6_0_SESSION_CHECKPOINTS_AND_CONTEXT_BRANCH_2026-12-31/`; contract `docs/SERVICE_PROTOCOL.md` section 3.7
- FC-PAGED-KV compile recovery and N5.0 integration recovery: `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/`
- N5.0 bounded request scheduler: `docs/research/N5_0_BOUNDED_REQUEST_SCHEDULER_2026-12-28/`; contract `docs/SERVICE_PROTOCOL.md`; forgeCORE compile handoff `docs/handoff/FORGECORE_5E80585_COMPILE_FIX_HANDOFF_2026-12-28.md`
- N4.0 + N4.1 validation campaign: `docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/`
- N4.1 bounded ExecutionSession protocol: `docs/research/N4_1_BOUNDED_EXECUTIONSESSION_PROTOCOL_2026-12-28/`; contract `docs/SERVICE_PROTOCOL.md`
- N4.0 reproducible bounded request contract and local service exposure: `docs/research/N4_0_REPRODUCIBLE_BOUNDED_REQUEST_CONTRACT_AND_LOCAL_SERVICE_EXPOSURE_2026-12-28/`
- N3.9 predictive residency, cache efficiency and sustained throughput: `docs/research/N3_9_PREDICTIVE_RESIDENCY_CACHE_EFFICIENCY_AND_SUSTAINED_THROUGHPUT_2026-12-27/`
- N3.8 evidence-driven adaptive execution and residency optimization: `docs/research/N3_8_EVIDENCE_DRIVEN_ADAPTIVE_EXECUTION_AND_RESIDENCY_OPTIMIZATION_2026-12-25/`
- N3.7 sustained hybrid execution, residency intelligence and asynchronous progress: `docs/research/N3_7_SUSTAINED_HYBRID_EXECUTION_RESIDENCY_INTELLIGENCE_AND_ASYNCHRONOUS_PROGRESS_2026-12-25/`
- N3.6 end-to-end hybrid execution pipeline and expert residency orchestration: `docs/research/N3_6_END_TO_END_HYBRID_EXECUTION_PIPELINE_AND_EXPERT_RESIDENCY_ORCHESTRATION_2026-12-24/`
- N3.5 cross-repository runtime contract reconciliation and hybrid execution consolidation: `docs/research/N3_5_CROSS_REPOSITORY_RUNTIME_CONTRACT_RECONCILIATION_AND_HYBRID_EXECUTION_CONSOLIDATION_2026-12-24/`
- N3.4 execution guard optimization, hybrid GPU performance and adaptive runtime policy: `docs/research/N3_4_EXECUTION_GUARD_OPTIMIZATION_HYBRID_GPU_PERFORMANCE_AND_ADAPTIVE_RUNTIME_POLICY_2026-12-23/`
- N3.3 practical inference, performance and runtime optimization: `docs/research/N3_3_PRACTICAL_INFERENCE_PERFORMANCE_AND_RUNTIME_OPTIMIZATION_2026-12-23/`
- FC-ASYNC-05 generic GPU MoE execution, expert residency and first genuine CUDA target inference: `docs/research/FC_ASYNC_05_GENERIC_GPU_MOE_EXECUTION_AND_EXPERT_RESIDENCY_2026-12-23/`
- FC-ASYNC-06 host-resident MoE expert memory, native device cache and sustained NemoChonk inference: `docs/research/FC_ASYNC_06_HOST_RESIDENT_EXPERT_MEMORY_AND_SUSTAINED_INFERENCE_2026-12-23/`
- R2: `docs/research/R2_PERFORMANCE_INTELLIGENCE/`
- R3/R3.1: `docs/research/R3_ADAPTIVE_ONBOARDING/`,
  `docs/research/R3_1_USER_CONTROLLED_VALIDATION/`
- R4: `docs/research/R4_UNIFIED_MEMORY_RESIDENCY/`
- R5: `docs/research/R5_ADAPTIVE_EXECUTION/`
- R6/R6.1: `docs/research/R6_ADVANCED_KV_CONTEXT_INTELLIGENCE/`,
  `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- R7: `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/`,
  `docs/handoff/R7_CORRECTION_2026-12-06.md`
- R8: `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/`,
  `docs/handoff/R8_CORRECTION_2026-12-06.md`
- R9: `docs/research/R9_OVERSIZED_MODEL_IO/`
- R10: `docs/research/R10_ARCHITECTURE_CONSOLIDATION/`
- R11.0: `docs/research/R11_WEIGHT_STREAMING/`
- R11.2: `docs/research/R11_2_MOE_EXPERT_STREAMING/`
- R11.3: `docs/research/R11_3_ASYNC_STREAMING/`
- R11.4: `docs/research/R11_4_EXPERT_BOUNDARY/`
- R11.5: `docs/research/R11_5_PAGED_KV_CACHE/`,
  `docs/research/R11_5_PAGED_KV_CACHE/FORGECORE_PAGED_KV_CONTRACT.md`
- R11.6: `docs/research/R11_6_NATIVE_KV_STATE_CACHE/`,
  `docs/research/R11_6_NATIVE_KV_STATE_CACHE/FORGECORE_CAPABILITY_AND_BLOCKERS.md`
- R11.7: `docs/research/R11_7_NATIVE_STREAMING_EXECUTION/`,
  `docs/research/R11_7_NATIVE_STREAMING_EXECUTION/FORGECORE_NATIVE_STREAMING_CONTRACT.md`
- R12.4 M1: `docs/research/R12_4_CUDA_PAGED_KV/`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/qwen1_5b_cuda_paged_kv.json`
- R12.4 M2: `docs/research/R12_4_CUDA_PAGED_KV/`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/qwen1_5b_cuda_paged_kv_m2.json`,
  `docs/research/R12_4_CUDA_PAGED_KV/CUDA_PAGED_KV_COW_CONTRACT.md`
- R12.4 M3: `docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m3_rtx3050_tests.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m3_cpu_tests_summary.log`
- R12.4 M3.1: `docs/research/R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m31_rtx3050_tests.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m31_cpu_tests_summary.log`
- R12.4 M3.2: `docs/research/R12_4_CUDA_PAGED_KV/M32_FULL_SEQUENCE_COW_LIFECYCLE.md`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m32_rtx3050_tests.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m32_cpu_tests_summary.log`
- R12.4 M3.3: `docs/research/R12_4_CUDA_PAGED_KV/M33_MULTI_MODEL_COMPATIBILITY_DIAGNOSTICS.md`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m33_rtx3050_tests.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m33_cpu_tests_summary.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m33_model_compatibility_matrix.log`
- R12.4 M3.4: `docs/research/R12_4_CUDA_PAGED_KV/M34_DTYPE_GEOMETRY_BOUNDARY_HARDENING.md`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m34_rtx3050_tests.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m34_cpu_tests_summary.log`,
  `docs/research/R12_4_CUDA_PAGED_KV/results/m34_dtype_geometry_matrix.log`
- R15: `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/`,
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/results/qwen1_5b_cuda_paged_status.json`,
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/results/r15_gpu_tests.log`,
  `docs/research/R15_GPU_OPERATIONAL_RELIABILITY/results/r15_cpu_tests_summary.log`
- Unified runtime handoff:
  `docs/handoff/R7_R8_R9_UNIFIED_RUNTIME_2026-12-06.md`

Current verification baseline (R11.7 native streaming execution integration,
2026-12-16):

```text
cargo test --workspace
1212 passed; 0 failed; 95 ignored
```

R11.7 wires the R11.3 async expert boundary into real `InferenceService` native
decode with actual-routing demand, static native consumption proof, shared
`SharedMemoryBudget` with the R11.6 native KV state cache, cancellation/failure
cleanup and DeepSeek-Coder-V2-Lite evidence; see
`docs/research/R11_7_NATIVE_STREAMING_EXECUTION/`. R11.6's native KV state cache
and R11.5's host paged KV engine remain in their directories. Dynamic per-layer
streamed expert binding, dense weight buffer handoff, native paged KV attention
and GPU/VRAM KV residency/transfer remain unimplemented and blocked on the
public forgeCORE contracts recorded in the R11.7 companion audit.

Current verification baseline (R12.4 M1 CUDA paged-KV vertical slice,
2026-12-18, code revision `1596edb`):

```text
cargo test --workspace --locked
1225 passed; 0 failed; 99 ignored

cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 4 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

R12.4 M1 adopts forgeCORE
`c7d80731e0aabf830e402f87699c1d6dacb0509f`, verifies the fresh 11-patch
native CPU/CUDA build and required R12.2-R12.4 symbols, adds safe owner-thread
GPU adapter/VRAM reservation accounting/model-level CUDA paged-KV policy and
opts into Qwen2.5-1.5B Q4_0 F16 paged KV in `InferenceService`/CLI. Real
RTX 3050 behavioral (argmax equal, top-10 overlap >=8, logit diff bounded by
`1.5*flash-vs-nonflash spread + 0.25`), zero-diff block remapping, corruption
proof, native counters/copied bytes=0 and zero-residue cleanup pass. GPU
prefix-sharing/COW, quantized KV, MLA/SWA/PLE, mixed placement,
DeepSeek/Qwen2.5-7B GPU paged KV, model-level dense CUDA streaming, quantized
CUDA experts, async kernel cancellation and performance claims remain
unimplemented; later stages are not marked complete. Evidence:
`docs/research/R12_4_CUDA_PAGED_KV/`.

Current verification baseline (R12.4 M2 paged-KV hardening, 2026-12-18, code
revision `3528203`):

```text
cargo test --workspace --locked
1230 passed; 0 failed; 103 ignored

cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 8 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

R12.4 M2 keeps the pinned forgeCORE revision
`c7d80731e0aabf830e402f87699c1d6dacb0509f` and the verified native artifacts
unchanged. It adds explicit pool states/reuse/LRU eviction, owner-view-verified
deferred release, audited separate host/device budget coordination, service
multi-sequence lifecycle/diagnostics and CLI `kv cuda-paged-m2`, plus explicit
COW rejection/contract documentation. Real Qwen2.5-1.5B Q4_0 F16 RTX 3050
evidence is recorded in
`docs/research/R12_4_CUDA_PAGED_KV/results/qwen1_5b_cuda_paged_kv_m2.json`:
two disjoint interleaved sequences match contiguous baseline tokens; bounded
free reuse advances assignment generations/counters while the sibling stays
mapped; deterministic LRU eviction; low-budget second-sequence rejection keeps
the surviving sequence valid; host and device budgets remain separate with zero
host fabrication; cleanup returns all budgets/native/runtime state to zero.
GPU prefix sharing/COW remains blocked on a missing forgeCORE native-safe
block-copy contract and is explicitly rejected, not emulated.

Current verification baseline (R15 GPU operational reliability and
orchestration, 2026-12-18, code revision `cfb07dc` at current forgeCORE pin
`52dd15a949915c27042aa3f603487ee4bf8dffba`):

```text
cargo test --workspace --locked -- --test-threads=1
1249 passed; 0 failed; 109 ignored

cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 13 passed
cuda_paged_status CLI ignored read-only test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

R15 adds RAMforge's explicit operational state model, read-only device
discovery, capability/readiness assessment, typed admission/preflight,
sequence-local isolation with Degraded/Failed escalation, staged deterministic
cleanup/shutdown with explicit recovery outcomes, enriched service
status/diagnostics and read-only CLI `kv cuda-paged-status`. Validation used the
current forgeCORE R14 pin and `native-r1211` (CPU libllama SHA-256
`2ecd6269...`; CUDA libggml-cuda SHA-256 `64c614dd...`). M1/M2, R11.6 and R11.7
remain green. Default parallel full-workspace execution briefly exposed an
unrelated timing-sensitive `async_streaming` coalescing test; the later M3
audit made that test deterministic with the existing worker-hold hook, after
which both serial and default-parallel full-workspace runs passed. R15 does not implement
native device reset/context recovery, async kernel cancellation, GPU COW or
performance claims. Evidence:
`docs/research/R15_GPU_OPERATIONAL_RELIABILITY/`.

Current verification baseline (R12.4 M3 forgeCORE R14 ownership and paged-KV
copy/fork/COW integration, 2026-12-18, forgeCORE pin
`52dd15a949915c27042aa3f603487ee4bf8dffba` with `native-r1211`):

```text
cargo test --workspace --locked --lib --tests -- --test-threads=1
1249 passed; 0 failed; 114 ignored
cargo test --workspace --locked --lib --tests   # default parallel
1249 passed; 0 failed; 114 ignored

cuda_paged_kv_m3_real (real RTX 3050, ignored GPU suite): 5 passed
cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 13 passed (tiny-qwen2moe fixture executed)
cuda_paged_status CLI ignored read-only test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

M3 integrates R14 per-resource deferred-release completion, native D2D copy,
sequence fork/shared ownership and transactional synchronous COW preparation
through public forgeCORE APIs; details, exact guarantees, test assertions,
failure-injection limits and non-claims are in
`docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md`.
The model-level fork path binds the destination placeholder before syncing the
source table at the same future generation, so stale destination validation
failures leave the source untouched; native sync/COW failures roll back spare
destinations and preserve mapping/generation, and context-drop finalization
retains pending blocks until the exact completion reports `Destroyed`. The
narrow real-model validation is Qwen2.5-1.5B Q4_0 F16 on RTX 3050 (fork
after committed prefix, automatic COW before forked decode, single-token
source/fork logit parity within `1e-3`, zero host staging, zero cleanup
residue). Async COW commit scheduling, in-flight kernel cancellation,
host-staged fallback, quantized KV, MLA/SWA/PLE, mixed placement, `Send + Sync`
handles, performance claims and full real-model COW decode coverage remain
unclaimed.

Current verification baseline (R12.4 M3.1 COW-aware admission, 2026-12-18,
forgeCORE pin `52dd15a949915c27042aa3f603487ee4bf8dffba` with `native-r1211`):

```text
cargo test --workspace --locked
1255 passed; 0 failed; 115 ignored

cargo test --workspace --locked --lib --tests -- --test-threads=1
1255 passed; 0 failed; 115 ignored

cuda_paged_kv_m3_real (real RTX 3050, ignored GPU suite): 6 passed
cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 13 passed (tiny-qwen2moe fixture executed)
cuda_paged_status CLI ignored read-only test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

M3.1 extends pure admission planning so decode writes on shared or natively
immutable pages include deduplicated COW spare-destination demand in capacity
and budget checks, with `logical_new_blocks` and `cow_blocks_required`
reported separately plus a specific `cow_spare_capacity_insufficient` rejection.
Admission remains read-only and acquires no reservations; the manager and
`DeviceMemoryBudget` remain the authoritative allocation boundary and reject
safely if capacity or COW ownership changes after planning. Explicit low-level
prepare/copy/manager operations are not admission-gated. Hardware evidence is
automated on RTX 3050; manual validation is **NOT TESTED**. Details:
`docs/research/R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md`.

Current verification baseline (R12.4 M3.2 full-sequence GPU paged-KV COW
execution and lifecycle, 2026-12-18, forgeCORE pin
`52dd15a949915c27042aa3f603487ee4bf8dffba` with `native-r1211`):

```text
cargo check --workspace --all-targets --locked
passed; pre-existing warnings only

cargo clippy --workspace --all-targets --locked
exit 0; no warnings in changed M3.2 code; pre-existing workspace warnings remain

cargo test --workspace --locked --lib --tests
1255 passed; 0 failed; 119 ignored

cargo test --workspace --locked --lib --tests -- --test-threads=1
1255 passed; 0 failed; 119 ignored

cuda_paged_kv_m32_real (real RTX 3050, ignored GPU suite): 4 passed
cuda_paged_kv_m3_real (real RTX 3050, ignored GPU suite): 6 passed
cuda_paged_kv_real (real RTX 3050, ignored GPU suite): 13 passed (tiny-qwen2moe fixture executed)
cuda_paged_status CLI ignored read-only test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

M3.2 acceptance criteria: **M3.2-A** full-sequence multi-token/multi-chunk
decode on a committed shared prefix and forks must match independent contiguous
behavior within the documented adaptive tolerance/top-10 overlap and a
standalone paged-KV baseline within `1e-3`, with source/fork isolation;
**M3.2-B** multiple forks (including fork of a mixed private/shared fork) must
share committed prefix pages, COW every touched shared block before mutation,
and make written destinations private with consistent ownership/generations;
**M3.2-C** normal finish, cancel, explicit unload, fork destruction orders,
failure cleanup and deferred release under an active native lease must retain
only blocks still owned/pending exact completion, release unique blocks, and
reconcile cleanly (repeated slot reuse included); **M3.2-D** COW-aware
admission must remain read-only, account separately for logical growth and
multi-block COW destinations with `cow_spare_capacity_insufficient` rejection,
and reconcile actual manager/budget allocations; **M3.2-E** diagnostics/replies
must expose shared/private block ownership and pending/cleanup state without
parallel telemetry; **M3.2-V** all preserved suites must remain green with
forgeCORE/Studio untouched. M3.2 adds explicit sequence unload, finish-drain
failure escalation and additive ownership counts on existing snapshot/reply
structures. COW remains synchronous/transactional over forgeCORE R14 public
APIs; hardware asynchronous copy failure and `Failed` release-completion
injection remain validation gaps. Manual validation is **NOT TESTED**. Details:
`docs/research/R12_4_CUDA_PAGED_KV/M32_FULL_SEQUENCE_COW_LIFECYCLE.md`.

Current verification baseline (R12.4 M3.3 multi-model compatibility and
operational diagnostics, 2026-12-18, forgeCORE pin
`52dd15a949915c27042aa3f603487ee4bf8dffba` with `native-r1211`):

```text
cargo check --workspace --all-targets --locked
passed; pre-existing warnings only

cargo clippy --workspace --all-targets --locked
exit 0; no new M3.3 warnings; pre-existing workspace warnings remain

cargo test --workspace --locked --lib --tests
1260 passed; 0 failed; 124 ignored (36 suites)

cargo test --workspace --locked --lib --tests -- --test-threads=1
1260 passed; 0 failed; 124 ignored (36 suites)

cuda_paged_kv_m33_real (real RTX 3050 + metadata boundaries, ignored): 5 passed
cuda_paged_kv_m32_real (real RTX 3050, ignored): 4 passed
cuda_paged_kv_m3_real (real RTX 3050, ignored): 6 passed
cuda_paged_kv_real (real RTX 3050, ignored, tiny fixture executed): 13 passed
cuda_paged_status CLI normal: 2 passed (1 ignored); ignored read-only JSON/human test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed
```

M3.3 acceptance criteria: **M3.3-A** inspect distinct local model families and
record an explicit matrix separating metadata/config, load, paged-KV execution,
fork/COW and lifecycle levels; **M3.3-B** at least one additional supported
model family executes real GPU paged-KV fork/COW/lifecycle (SmolLM2-135M
`llama`, qwen2moe fixture F32/F16/BF16) while Qwen2.5-1.5B `qwen2` M3.2
baseline remains green; **M3.3-C** RAMforge-owned compatibility corrections
reject GGUF/plan architecture or geometry mismatch, stale loaded metadata,
unsupported attention features (MLA/SWA/PLE/soft-cap/ALiBi/heterogeneous/
nonstandard head dims), invalid geometry/context/config and excessive effective
headroom before unsafe execution; **M3.3-D** bounded structured
`model_configuration_diagnostic` and `capacity_assessment` fields plus CLI
human/JSON output preserve existing fields; **M3.3-E** unsupported models,
capacity insufficiency, low ledger budget, invalid-token-after-COW and
initialization rollback/recovery paths are deterministic and clean; **M3.3-V**
all preserved regressions pass. Qwen2.5-7B/32B are capacity-insufficient on the
4 GiB-class RTX 3050 (metadata/config only, not executed); DeepSeek V2
Lite/GPT-NeoX/LFM3/Idol are metadata/config rejections only. No quantized KV,
MLA/SWA/PLE, async COW scheduling, kernel cancellation, hardware fault
injection or performance claim. Manual validation: **NOT TESTED**. Evidence:
`docs/research/R12_4_CUDA_PAGED_KV/M33_MULTI_MODEL_COMPATIBILITY_DIAGNOSTICS.md`.

Current verification baseline (R12.4 M3.4 dtype, block-geometry and operational
boundary hardening, 2026-12-18, forgeCORE pin
`52dd15a949915c27042aa3f603487ee4bf8dffba` with `native-r1211`):

```text
cargo check --workspace --all-targets --locked
exit 0; pre-existing warnings only

cargo clippy --workspace --all-targets --locked
exit 0; no new M3.4 warnings; pre-existing workspace warnings remain

cargo test --workspace --locked --lib --tests
1263 passed; 0 failed; 128 ignored (37 suites)

cargo test --workspace --locked --lib --tests -- --test-threads=1
1263 passed; 0 failed; 128 ignored (37 suites)

cuda_paged_kv_m34_real (real RTX 3050 + capacity/rollback, ignored): 4 passed
cuda_paged_kv_m33_real (real RTX 3050 + metadata boundaries, ignored): 5 passed
cuda_paged_kv_m32_real (real RTX 3050, ignored): 4 passed
cuda_paged_kv_m3_real (real RTX 3050, ignored): 6 passed
cuda_paged_kv_real (real RTX 3050, ignored, tiny fixture executed): 13 passed
cuda_paged_status CLI normal: 2 passed (1 ignored); ignored read-only JSON/human test: 1 passed
preserved R11.6 Qwen native KV state regression: 3 passed (split logit diff 0e0)
preserved R11.7 DeepSeek CPU streaming execution regression: 1 passed (budget 291117788 -> 0)
```

M3.4 acceptance criteria: **M3.4-A** real-model F16/F32/BF16 execution agrees
across config/layout/allocation/sequence/execution/cleanup with mismatched and
quantized dtypes rejected safely; **M3.4-B** checked block/context/partial-final
block geometry, overflow rejection and context/budget boundaries hold for
real SmolLM2 block sizes 1/3/8; **M3.4-C** conservative capacity distinctions
(known/unknown free, ledger zero, geometry-insufficient) and partial-allocation
rollback/recovery are explicit and clean; **M3.4-D** additive structured
capacity/admission geometry diagnostics preserve existing JSON/human fields;
**M3.4-E** scope/ownership boundaries and zero-residue cleanup preserved;
**M3.4-V** all M3.1–M3.3 and workspace/CLI/R11.6/R11.7 regressions pass.
Manual validation: **NOT TESTED**. No quantized KV, MLA/SWA/PLE, mixed
placement, async COW, in-flight cancellation, fault injection or performance
claim. Evidence:
`docs/research/R12_4_CUDA_PAGED_KV/M34_DTYPE_GEOMETRY_BOUNDARY_HARDENING.md`.
R12.4 M4 Dynamic Expert Execution Integration was executed in the bounded
NIGHT-DYNAMIC-EXPERT-2026-12-19 campaign over existing pinned R14 public
R11.8/R12.3 expert APIs (real CPU callback-scoped R11.8 evidence and
quiescent-boundary R12.3 F32 tiny-fixture CUDA evidence; evidence:
`docs/research/NIGHT_DYNAMIC_EXPERT_2026-12-19/`). The next proposed step is
**not started** and requires a coordinated forgeCORE public contract handoff
(callback-scoped CUDA demand-time expert upload/binding, async staging/overlap
completion primitives, quantized/F16/BF16 CUDA expert parity and native
fallback/coverage counters): https://github.com/NeonMC23/RAMforge/issues/10.

The follow-up **NIGHT-CUDA-DEMAND-STREAMING-2026-12-19** campaign re-audited
public `52dd15a`/`98dfd56` (no callback-scoped CUDA demand contract at that
point), then adopted forgeCORE's subsequent verified public revision
`55166f98327187c45be245c7b734e90555ab2192` (callback-scoped CUDA demand +
native fallback counters, patch 0013/13-patch series) and implemented the
RAMforge adapter and `InferenceService` integration. RTX 3050 F32
`tiny-qwen2moe` evidence proves real callback demand, native external
consumption with `copied_bytes=0`, GPU/CPU parity, corrupt-upload sensitivity,
fallback counters (zero full binding, positive intentional partial binding),
failure/stale-generation/budget rollback and zero budget/native residue;
existing R11.8 CPU and R12.3 quiescent regressions pass on the new pin
(workspace 1263/0/135; CPU 3/3; R12.3 2/2; new CUDA demand 2/2). Remaining
separate work: non-fixture real-model F32 callback validation,
F16/BF16/quantized CUDA callback, async SSD→RAM→VRAM overlap, in-flight
cancellation, hardware fault-injection/performance evidence; manual validation
NOT TESTED. Evidence: `docs/research/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`.

The follow-up **REAL-MOE-CUDA-VALIDATION-2026-12-19** campaign inventoried
existing local artifacts without downloading/copying/converting/relocating:
14 unique model directories with only two MoE families. It selected
DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M (`deepseek2`, 9.653 GiB, 78 routed
tensors 52 Q4_K/14 Q5_0/12 Q8_0) after forgeCORE issue #4 confirmed the
pinned native descriptor accepts those dtype classes without API/pin change,
and rejected Qwen3.8-177B IQ2_M metadata-only (`qwen4exp`, 74.586 GiB,
IQ2_S/IQ4_NL unsupported/infeasible, never loaded/executed). Minimal RAMforge
changes added strict validated-dtype admission (`F32`, `Q4_K`, `Q5_0`,
`Q8_0`) with exact ggml row-size/byte-length checks, placement-aware
GPU-only external binding with CPU native fallback, and finite quantized
corruption handling. Real RTX 3050 run (`gpu_layers=4`: GPU layers 24–26,
CPU layers 0–23; `real_moe_cuda_execution` 1/1) proved exact baseline parity
(0.0/0.0 prompt/next), 52 callback windows (46 CPU fallback + 6 GPU
external), 141 external CUDA resources/uploads/native consumptions with
copied bytes 0, upload bytes 296,468,480, device peak 75,694,080, host
staging peak 3,063,808, corruption diff 0.8230342864990234, GPU fallback 0
under full binding vs CPU fallback 414 consumptions/779,649,024 bytes,
partial-binding GPU fallback +78/164,003,840 with +9 external consumptions,
recovery GPU fallback +0 with +87 external consumptions, failure/stale/
1-byte-budget rollback with zero residue, and clean close (host
313,114,624->0 peak 316,178,432; device 0; native live/bound/copied 0/0/0
destroyed 141; runtime owned/registered/inflight/leases/bindings 0). Raw
timings are recorded without performance claim. Remaining separate scope:
F16/BF16/other quantized dtypes, larger/full-model memory strategies,
`qwen4exp`/IQ2/IQ4 contract support, async SSD->RAM->VRAM overlap, in-flight
cancellation hardware tests, fault injection/device loss, broader real-model
and performance evidence; manual validation NOT TESTED. Evidence:
`docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/`.

R7/R8 real hardware tests and transfer measurements are recorded in their
correction handoffs. R9 has genuine legacy CPU out-of-core evidence; ForgeCore
streaming, VRAM out-of-core execution and dynamic movement remain blocked. See
`docs/handoff/R9_2026-12-07.md` and
`docs/handoff/R9_R10_2026-12-07.md`.

R10.0/R10.1 implemented the canonical contracts and the shadow planner. The
shadow planner never applies a plan, reserves a real resource or calls a native
operation. R9's schema-2 evidence path was reproduced; 1.5B/7B shadow plans and
a 7B 512 MiB strict abstention are recorded. The 177B artifact is
80,086,292,992 bytes, `qwen4exp`, 512 experts (10 routed), and is not executable
by the current RAMforge capability gate.
