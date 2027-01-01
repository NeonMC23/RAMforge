# RAMforge

RAMforge is the main local inference runtime product and central source of truth for the RAMforge ecosystem. It is designed to run AI models that may be significantly larger than the available RAM or VRAM by treating RAM, VRAM, and storage as a hierarchical memory system.

## Ecosystem role

Dependency direction: `RAMforge Studio → RAMforge → forgeCORE → llama.cpp/ggml → hardware`.

- **RAMforge** (this repository) owns inference orchestration and supervision, memory/resource/device management, model execution and lifecycle, the official `ramforge` CLI and `ramforge-tui`, runtime benchmarks/reliability/operational tooling, and stable integration interfaces.
- **forgeCORE** (<https://github.com/NeonMC23/forgeCORE>) is the independent foundational native abstraction over llama.cpp/ggml. RAMforge consumes `forge-core` through a pinned immutable Git revision (`2be18b38a3416c02d064f03235defc17a16af0b1`) and does not call llama.cpp/ggml FFI directly. The consumption contract, fresh-checkout steps and deliberate upgrade procedure are in [docs/FORGECORE_INTEGRATION.md](docs/FORGECORE_INTEGRATION.md).
- **RAMforge Studio** (<https://github.com/NeonMC23/RAMforge-Studio>, renamed from `NeonMC23/forge`) is the future model-engineering environment. Studio consumes RAMforge through stable interfaces; RAMforge does not depend on Studio.

Integration surfaces available today are the official CLI (`--json` outputs), the local JSON-lines service (`ramforge serve --stdio`), and the Rust library crates. See the Studio foundation documentation for the ecosystem map and staged integration strategy: <https://github.com/NeonMC23/RAMforge-Studio/blob/main/docs/studio/INTEGRATION_CONTRACT.md>.

> **FC MoE residency efficiency — request-bounded adaptive GPU/MoE context sizing (2027-01-01 — bounded RTX 3050 PASSED; modest wall-time gain under noisy host, deterministic I/O reduction):** on public baseline `8b60d1498422b4fad392b5553f3d28acd7b4d707` and unchanged forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1` / native `b13531` pins, RAMforge adds generic model-agnostic request-bounded adaptive native context sizing (`InferenceService::with_adaptive_gpu_context()`, enabled by `serve`) for GPU host-resident automatic MoE-cache serving. If the 256-cell admission preserves the exact loaded placement, the session starts at the native 256-cell minimum and grows in 256-token steps on demand up to the configured `--context` maximum before generation; incompatible placement/admission falls back to the configured full context, `capabilities.max_context_tokens` remains the configured maximum and `status.effective_context_tokens` reports active context. No VRAM limit increase, no extra GPU placement, no cache-priority change and no model/expert/layer special case. Actual NemoChonk routing trace (3,584 records) reproduces baseline 10,807 hits / 26,962 misses / 85,941.38 MiB direct I/O at 253 slots; static top-k bound (10,799) and per-layer/capacity simulations show online replacement already near optimum and capacity limiting (280 selections/token, 63.88 GiB post-eviction re-misses). RTX 3050 16+128 acceptance: all 128 token IDs/text identical; cache 848,994,688 B/253 → **942,538,752 B/281 slots** (one-token target completed), hits **10,807→11,505**, misses **24,753→24,055**, direct I/O **85,941.38→83,716.50 MiB (−2.59%)**, observed GPU 3,395,723,264 B within admitted 3,714,033,280 B / free 3,770,023,936 B (256 MiB headroom included), peak GPU 3,666,870,272 vs 3,654,287,360 B (+12,582,912 B, >256 MiB free), RSS unchanged ~878 MB, unload clean 4→0. Pooled five interleaved paired runs of the adaptive implementation (two on earlier identical adaptive build, three on final `bf09f55d…`) mean decode **−2.29%** / median **−2.81%**, decode tok/s **+2.36%**, direct I/O −2.59% (final-only three-pair subset mixed under shared-host contention outlier; deterministic counters primary evidence). 301-token prompt grows context 256→512 with baseline-identical output; repeated short, `generate_bounded`, reload-in-process and unload all clean; context-limit-256 termination/recovery, DeepSeek 8192 full-context fallback (20/28 identical) and 256 (28/28 identical), external strategy 4/41 unchanged, cancellation 0.475 s and clean unload all pass. `cargo check`/`cargo clippy --workspace --all-targets` exit 0 (0 errors/189 pre-existing warning lines), targeted adaptive tests 2/0, workspace library 1,328/0/8 pre-rebase and 1,338/0/8 across 3 suites after rebasing onto concurrent public N7.0 `6a5c276c` (post-rebase check/Clippy exit 0; rebuilt rebased binary `bc2464ed…`; hardware evidence on pre-rebase adaptive binary `bf09f55d…`), native verifier exit 0, `git diff --check` clean; full all-target integration tests not run. Modest shared-host wall gain and bounded 256-cell/cache-target limits disclosed; no production/quality/full-GPU/long-context/soak/manual claim. Report `docs/research/FC_MOE_RESIDENCY_EFFICIENCY_2027-01-01/README.md`; issue #67.

> **N7.0 resource-aware runtime scheduling (2027-01-01 — PARTIALLY VALIDATED: CPU/CUDA-linked/CPU protocol PASS; RTX partial/inconclusive due external GPU pressure):** `RequestScheduler` now performs additive resource-aware admission/selection against fresh host and device availability with per-request logical reservation envelopes, derived outstanding-reservation totals, policy-order deferral/reconciliation, atomic check-and-reserve admission, stale/missing observation fail-closed behavior, reservation release on all terminal paths, and additive `resource` diagnostics/counters/error kinds. Demand derives only from existing `GenerationResourceLimits` plus effective bounded-CPU limits; reservation state lives on existing request records with no second ledger; host/device domains stay separate and native allocation/ownership remains forgeCORE-owned. Service `scheduler_submit`/`scheduler_status`/selection paths use existing bounded-CPU/GPU admission, residency and `DeviceMemoryBudget` observations, with queued-deferred service retry; existing FIFO/fair-share, deadlines, cancellation, session budgets, bypass protection and direct/session compatibility preserved. Validation: check exit 0, Clippy exit 0/189 warning lines (6 new N7.0 warnings cleared), focused scheduler 20/20 + service_server 13/13, dependency contract 4/4, CPU workspace **1,445/0/169 across 49 suites**, CUDA-linked workspace **1,445/0/169 across 49 suites**, N5 **100/100** + N4 **124/124** + N6 **105/105** dense-CPU protocol regressions, native verifier exit 0. RTX first bounded run passed 17 checks before a harness-only error; rerun blocked by unrelated NemoChonk process using ~3.46–3.50 GiB of 4 GiB RTX 3050 (~288–330 MiB free), not interrupted — remaining RTX validation is **inconclusive/blocked, not a pass**; no performance/hardware-ready claim. No forgeCORE/native/Studio change or new provider handoff. Report `docs/research/N7_0_RESOURCE_AWARE_RUNTIME_SCHEDULING_2027-01-01/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/n7-validation-evidence/`; commits `bd13ef9`, `3f60bf4`; RAMforge issue #66 / Project #6 item `PVTI_lAHOBCifs84BwXpczhXET6E` Review (open).

> **Dynamic-expert callback upload lifecycle integration and bounded NemoChonk acceptance (2027-01-01 — CPU/CUDA-linked/RTX 3050 PASSED; actual NemoChonk partial-GPU acceptance PASSED; full-model/performance/manual deferred):** on public RAMforge `1ccd1c0` and unchanged forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1` / native `b13531` + 16-patch/30-file provenance, `CudaDynamicExpertBridge`'s callback-scoped provider-async path now integrates the generic FC-TRANSFER-LIFECYCLE contracts on its actual `GpuExpertDemandHandler` execution path: cancellable provider submission (`GpuCancellationRequest`), explicit pre-submission cancellation, honest completion/non-interruptible outcomes, provider `abandon` for pending callback uploads, owner-thread drain via provider terminal records, retained staging/target/base-owner/device-budget ownership across callback return, bounded per-upload lifecycle reports, additive stats/residual/service `gpu_execution` diagnostics, and retryable `try_shutdown()` (`Busy`/`DeviceUnavailable`/clean). Non-`Send` `GpuExpertDemandExecution<'_>` remains callback-confined; provider-scheduled `Send` jobs use provider abandonment/history rather than a duplicate retirement queue; `GpuOwnerRetirementQueue` remains paged-KV-only. The wrapper API gap (`GpuExpertPendingUpload` lacking cancellation/abandonment/identity) is handed off separately as forgeCORE issue #37; no forgeCORE/native/Studio change. Validation: CPU and CUDA-linked workspaces **1,434 passed / 0 failed / 169 ignored across 49 suites** each; Clippy exit 0; dependency contract 4/0; native verifier exit 0; new RTX dynamic tests (normal completion, repeated pre-submit cancellation, pending cancel→callback-return→abandonment→owner-thread drain with budget-reuse refusal, cancellation races observing pre-submit/completed-before/non-interruptible outcomes) and existing dynamic/FC-TRANSFER/paged/session/GPU-service regressions all pass; one pre-existing unsupported `qwen2moe` service-gate failure remains unchanged. Bounded actual NemoChonk acceptance: exit 0, guard no breach, 4 GPU layers (3 transformer + output) within admission, 200/200 provider async H2D jobs, 200 terminal callback upload reports, outputs `[1035,1032]` `"# "` and `[1266,1035]` `"\n\n#"` matching the bounded CPU reference at two-token scope, mappings 3→0, unload `errors=[]` and residual clean. Report `docs/research/DYNAMIC_EXPERT_UPLOAD_LIFECYCLE_INTEGRATION_2027-01-01/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/dynamic-expert-lifecycle-evidence/`; RAMforge issue #65 / Project #6 item `PVTI_lAHOBCifs84BwXpczhW9rd8`; forgeCORE handoff #37. No full-GPU/long-context/performance/soak or manual validation claim; forced real-model cancellation/abandonment injection remains untested (fixture-covered).

> **FC-TRANSFER-LIFECYCLE consumer integration (campaign 2026-12-31, validation completed 2027-01-01 — CPU/CUDA-linked/RTX 3050 PASSED; large-model/manual validation deferred):** RAMforge adopts public forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1` (pin commit `1cb287a`; descendant of `10ed781...`; unchanged native `b13531` + 16-patch/30-file manifest `68576294...`, separated CUDA artifact SHA-256 `f5d3ea18...`) and integrates its additive `GPU_CANCELLATION_CONTRACT_VERSION=1`, `GPU_OWNER_RETIREMENT_CONTRACT_VERSION=1` and `GPU_SESSION_RETIREMENT_CONTRACT_VERSION=1` contracts on real execution paths. `CudaExternalExpertManager` adds cancellable slice/group submission with no-side-effect pre-submission cancellation, honest completion-race and non-interruptible pending cancellation outcomes, standalone async-job abandonment with retained staging/owner/device budget until provider-terminal drain (grouped jobs reject independent abandonment), cleanup refusal while pending, and lifecycle/snapshot diagnostics for running, cancellation-requested, abandoned-retained, shutdown-blocked, failed-retained/restart-required and fully-released terminal states. `CudaPagedKvManager` retires model-level copies through `GpuOwnerRetirementQueue`, retaining owned stream, reserved/base `GpuBuffer` owners and budget while pending, blocking premature release/reuse/cleanup, finalizing only after owner-thread drain proof, and providing retryable `try_shutdown()` (`Busy`, `DeviceUnavailable`/restart-required, `CleanupIncomplete`). The intervening D09/D10 scratch-pool cache is also integrated: cleanup trims idle scratch buffers before verified zero-owned-bytes shutdown and snapshots expose scratch-pool counters. Standalone provider `GpuPagedKv` session retirement uses `retirement_observation()`/`try_shutdown()` and probe fields; Context copies remain caller-owned/unassociated. Validation: dependency contract 4/0; CPU workspace **1,430 passed / 0 failed / 165 ignored across 49 suites**; CUDA-linked workspace **1,430 passed / 0 failed / 165 ignored across 49 suites**; Clippy exit 0 (188 warning lines, no new warnings in touched paths); native verifier exit 0; bound RTX 3050 `fc_transfer_lifecycle_real` 2/2, manager pending retirement 1/1, `cuda_external_experts_real` 6/6, `cuda_paged_kv_m3_real` 6/6, tiny-Qwen2-MoE paged lifecycle 1/1, R15 5/5, m32 4/4, session checkpoint 1/1, GPU service placement/cancel/reload 1/1/1 (one pre-existing unsupported m33 `qwen2moe` service-gate failure recorded). No forgeCORE/native/Studio/replay-patch change; no NemoChonk 95B/DeepSeek/large-model/performance/soak or manual validation claim. Report `docs/research/FC_TRANSFER_LIFECYCLE_CONSUMER_INTEGRATION_2026-12-31/README.md`; evidence `/home/neon/Documents/CODE LOCAL/forge/fc-transfer-lifecycle-evidence/`; issue [#64](https://github.com/NeonMC23/RAMforge/issues/64), Project #6 item `PVTI_lAHOBCifs84BwXpczhW9Dfk` Done. Next step toward real NemoChonk inference: extend these generic gates to the callback-scoped `CudaDynamicExpertBridge` provider async upload path, then run bounded actual-NemoChonk partial-GPU acceptance (existing 4 GiB envelope, small context, parity/cancel/shutdown).

> **FC practical NemoChonk hybrid inference — real prompt/decode acceptance and generic default MoE batching (2027-01-01 — bounded RTX 3050 PASSED; long-context/soak/manual deferred):** on campaign-start public `main` `1ccd1c0b259238463c1fbd68a84f80cd558ee20d`, rebased before publication onto concurrent public `main` `341734782378278c8f476b5b3f6e7af53e4084e2` (unchanged forgeCORE `2be18b38a3416c02d064f03235defc17a16af0b1`, native `b13531` 16-patch/30-file manifest `68576294...`, CUDA artifact `f5d3ea18...`), `ramforge serve --device gpu --gpu-auto-layers --gpu-expert-residency` now derives generic bounded default batching when neither `--batch` nor `--ubatch` is explicitly supplied: **16/16** for host-resident automatic MoE cache (`HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS`) and **1/1** for external device-model residency, while preserving explicit values/validation, with no model-name/fingerprint branch, public API/ABI or forgeCORE/native change. On the 53.38 GB NemoChonk 95B artifact, a real 16-token prompt generated **128 tokens** (`stop_reason=max_tokens`; full text and all token IDs identical to baseline and explicit 16/16): prompt **4.549 s**, decode **46.832 s** (**2.712 tok/s**), process storage **93.457 GB**, native direct I/O **85,941.38 MiB**, balanced cache **848,994,688 B / 253 slots** (28 layers; 30.39% hits on ≤8 path, 0% on >8 path), GPU placement **38/41 layers** with **56 host-resident routed tensors / 47,915,728,896 B** and **536 MoE-only host tensors** verified, observed GPU **3,383,304,192 B** within admission **3,770,023,936 B**, peak GPU **3,654,287,360 B**, peak RSS **4.60 GB** / anon+swap **878.3 MB**, unload `terminated`/errors `[]`/mappings **4→0**. Mid-generation cancellation after 3 tokens returned `cancelled` in **0.443 s** and cleanly released mappings/VRAM; sampling variation, `top_k=1` greedy equality, invalid-temperature/top_k rejection+recovery, context-256 `context_length` termination+recovery, DeepSeek regression (28/28 layers, 984,023,040 B, identical output, unload 2→0), external-strategy regression (4/41 layers, cache 0, identical output, unload 3→0) and batch-17 fail-closed admission all passed. Measured bottleneck: 28 routed layers × 10 experts/token vs 253 native cache slots (~1.8% of 14,336 layer-expert slots), 85.9 GiB I/O for 144 tokens; working-set-first gave only ~1.8% decode gain and was slower on the 62-token prompt, so balanced priority remains default. Automated validation: targeted new CLI test 1/0; CLI unit 5/0 + lib 46/0; core lib 159/0; CLI integration 30/0/76 ignored across 8 binaries; `cargo check --workspace --all-targets` exit 0; `cargo clippy --workspace --all-targets` exit 0 (188 pre-existing warning lines, 0 errors); native verifier exit 0; bounded RTX 3050 acceptance/regressions passed; workspace --lib suites 1,322/0/8 across 3 suites; full all-target integration invocation not completed under host link contention. Limits: bounded small-context partial-GPU acceptance only; no broad quality, full-GPU, long-context-growth, soak/fault-injection or manual claim. Report `docs/research/FC_PRACTICAL_NEMOCHONK_HYBRID_INFERENCE_2027-01-01/README.md`.

> **Bounded request scheduler over local JSON-lines service (N5.0, 2026-12-28):** `ramforge serve --stdio` now has an opt-in single-context bounded queue (`scheduler_configure`, `scheduler_status`, `scheduler_submit`, `scheduler_request_status`, `scheduler_cancel`) with `max_queue` (default 16, 1..=4096 waiting), `max_history` (default 64, 1..=4096), monotonic request IDs, deterministic `fifo` or default `fair_share` policy (session/fairness-key groups, cumulative served work `1+prompt_tokens+generated_tokens`), optional queue-wait deadlines, execution deadlines through existing bounded guards, queued/active cooperative cancellation, session-budget enforcement through `ExecutionSession::execute_bounded`, structured `scheduler_token`/`scheduler_terminal` events, shutdown drain and fail-closed `scheduler_busy` rejection of bypassing direct/session commands while active; idle direct/session and N4.0/N4.1 behavior are unchanged. N5 baseline validation on N4 base `409b1b6` passed (`cargo check`/Clippy exit 0, 0 errors/183 warning lines; workspace **1,417 passed / 0 failed / 160 ignored**; focused tests 10/12/2/14/2; dense CPU fixture bounded 3/session 8/prefix 1/cancel 1; JSON-lines **100/100 N5 + 124/124 N4 regression**). Concurrent public `main` advanced to `26a4970` (FC-PAGED-KV adoption); N5 was rebased (`9d71a85`) and a RAMforge macro-hygiene compile bug fixed (`ef5fb7a`). The external forge-core `5e80585` compile blocker (forgeCORE issue [#25](https://github.com/NeonMC23/forgeCORE/issues/25)) was corrected in public forgeCORE `10ed781afb45f712b7628a8b024ed6c9d2a79a70` and adopted by RAMforge commit `3c8a75c`; the real public-dependency integrated CPU baseline passes check, Clippy (0 errors, 190 warning lines), workspace **1,419 passed / 0 failed / 160 ignored**, focused tests 10/12/2/14/2, dense-fixture bounded 3/session 8/prefix 1/cancel 1, N5 JSON-lines **100/100**, N4 regression **124/124**, dependency contract 3/0 and 16-patch native CPU verifier exit 0 on a separated validation tree. GPU/CUDA/NemoChonk/DeepSeek/hardware validation **Deferred / Not tested**; canonical native tree remains the old 14-patch build. Contract `docs/SERVICE_PROTOCOL.md`; reports `docs/research/N5_0_BOUNDED_REQUEST_SCHEDULER_2026-12-28/README.md` and `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md`; tracking issue #61; canonical old 14-patch native tree not modified (forgeCORE correction tracked separately in forgeCORE #25).

> **Bounded session checkpoints, restore and context branching (N6.0, 2026-12-31 — implemented and CPU validated; GPU/hardware validation deferred):** `ExecutionSessionPolicy` adds an opt-in bounded host-RAM `checkpoint_cache` (`NativeKvStateConfig`, requires `context_reuse=allow_prefix_reuse` and prefix-reuse-capable service/model) reusing existing `NativeKvStateCache` native sequence-state snapshots. New JSON-lines commands `session_checkpoint_create`, `session_checkpoint_list`, `session_checkpoint_restore`, and `session_checkpoint_release` capture exact resident token sequences (`prompt_tokens + token_ids[..continuation_tokens_decoded]`), enforce exact `NativeKvContextKey` compatibility, allow restore in `ready` or after fresh context reconstruction in `needs_context_reset`, install the checkpoint token sequence as the reusable prefix for sequential branching, support release/eviction/typed errors and separate host `SharedMemoryBudget` accounting, reject provider-owned CUDA paged-KV fail-closed, and verify checkpoint cache shutdown during session unload/cleanup (`SessionCheckpointCleanupReport` in snapshot/close response). Existing sessions/clients without `checkpoint_cache` are unchanged; checkpoints are process-local, session-owned and not durable across restart. Authorized CPU validation campaign passed: check exit 0, Clippy 0 errors/190 pre-existing warning lines, focused native_kv_state 9/0, execution_session 4/0, service_server 13/0, request_scheduler 10/0, dependency contract 3/0, workspace **1,424 passed / 0 failed / 161 ignored**, fixture suites bounded 3/session 8/prefix 1/cancel 1 + corrupt-restore fail-closed 1/0, N6 JSON-lines **105/105** (branches matched fresh full-reset baselines with full prefix reuse; eviction/capacity/accounting/release/busy/cancel/cleanup/fail-closed paths), N5 regression **100/100**, N4 regression **124/124**, native CPU verifier exit 0. Reports `docs/research/N6_0_CPU_VALIDATION_CAMPAIGN_2026-12-31/README.md` and `docs/research/N6_0_SESSION_CHECKPOINTS_AND_CONTEXT_BRANCH_2026-12-31/README.md`; tracking issue #62; contract `docs/SERVICE_PROTOCOL.md` section 3.7. **GPU/CUDA bounded validation was completed later in the G1–G4 campaign (below); NemoChonk/DeepSeek/large-model and performance hardware validation remains Deferred / Not tested**; no forgeCORE/native/Studio changes.

> **GPU validation campaign G1–G4 (2026-12-31 — bounded RTX 3050 GPU validation PASSED; large-model/performance campaigns remain deferred):** on RAMforge `9bf5de8` with unchanged forgeCORE pin `10ed781...` and native `b13531` + 16-patch/30-file manifest `68576294...`, a fresh `build-cuda` was built from the separated validation tree and verified on the RTX 3050 Laptop GPU (driver 620.85.02, CUDA 13.5.37; artifact SHA-256 `f5d3ea18...`, 7 CUDA procedure symbols, load registry CUDA0+CPU). **G1 PASS:** preflight, 1 MiB runtime smoke, configure/build, artifact/load verification, native verifier exit 0. **G2 PASS (required lifecycle):** `gpu_foundation_cuda` 7/0, `cuda_async_real` 3/0, `cuda_deferred_release_real` 2/0, `cuda_paged_kv_ownership_real` 6/0; a separate supplementary forgeCORE expert-transfer test had an intermittent failure (2 fails/3 runs) handed off as forgeCORE issue [#34](https://github.com/NeonMC23/forgeCORE/issues/34), not patched. **G3 PASS:** GPU serve 34/34 JSON-lines checks (7 GPU layers, 6 transformer layers, CUDA buffers/KV observations, deterministic GPU generation, cancellation, clean unload returning VRAM), `--gpu-expert-residency` admission 23/23 (projected 386,280,448 B <= free 3,846,701,056 B; batch/ubatch 1), existing GPU placement/cancellation/repeated-load-unload tests 3/3. **G4 PASS:** supported GPU contiguous checkpoint path 41/41 (9-token branches A/B matched fresh GPU baselines with full prefix reuse; checkpoint 110,876 B; clean release/unload), provider-owned CUDA paged-KV checkpoint operations fail closed with documented reason and no state/accounting/cleanup corruption in new GPU test commit `8f0449b`; independent tiny-Qwen2-MoE paged-KV lifecycle 1/1. Final workspace **1,424 passed / 0 failed / 162 ignored**, Clippy 0 errors/190 warning lines, check/rustfmt/diff/native verifier clean. Report `docs/research/GPU_VALIDATION_CAMPAIGN_G1_G4_2026-12-31/README.md`; tracker issue [#63](https://github.com/NeonMC23/RAMforge/issues/63). NemoChonk 95B/DeepSeek/large-model GPU campaigns, performance/soak and hardware fault injection remain **Deferred / Not tested**; no production/performance claim.

> **Paged-KV transactional provider adoption (FC-PAGED-KV consumer campaign, 2026-12-28; compile-recovery/adoption validation updated 2026-12-31):** RAMforge pins forgeCORE `10ed781afb45f712b7628a8b024ed6c9d2a79a70` (corrected B2 compile recovery on the FC-PAGED-KV-D08/B3 baseline; native `b13531` + **16-patch / 30-file** series, manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; CPU compile/tests validated on a separated 16-patch CPU native tree, canonical sibling native tree still the old 14-patch build). Removed the placeholder-bind + `Memory::copy_seq` populated-fork workaround; fork now uses the provider's single atomic `gpu_paged_kv_fork_sequence` transaction; manager fork/COW rely on provider mirror reconciliation instead of source-generation rebinds or generic memory mutations. Guarded/removed generic `Memory`/state mutation paths while provider-owned paged-KV is active (`try_clear_kv`, range removal, state export/import/size; contiguous generation/probes/snapshots fail closed), added provider mirror-integrity/sync and mutation-integrity observations, routed callback expert cleanup through atomic `unbind_expert_group`, and propagated transactional copy/COW outcomes (`FailedRolledBack` vs `FailedRetained`/`ProcessRestart`) through manager errors, reports, service state and fail-closed retention. The corrected pin was CPU-validated with the integrated RAMforge baseline (workspace 1,419/0/160; N5/N4 JSON-lines 100/100 + 124/124; see [compile-recovery report](docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md)); GPU/CUDA/native-hardware validation and canonical 16-patch rebuild remain deferred, and no hardware correctness claim is made. Manual validation NOT TESTED. Tracking: RAMforge issue #60, Project #6 item `PVTI_lAHOBCifs84BwXpczhVqFs8`.

> **Generic bounded CPU inference (2026-12-23):** `ramforge serve --bounded-cpu` now executes `nemochonk` (and existing forgeCORE-supported architectures) through a metadata/architecture-capability/policy-driven bounded CPU gate, without model-name or target-fingerprint special cases in the generic path. On the actual 53.38 GB NemoChonk MoE target, two fresh standard-path processes produced deterministic greedy outputs `[1] → [1035,1032]` (`"# "`) and `café naïve — résumé` → `[1266,1035]` (`"\n\n#"`), with bounded admission/residency within the 864.8 MB anonymous allowance, clean unload (two-shard mappings 2→0), and unchanged artifact/provider/native pins. General/GPU/unbounded `nemochonk` execution remains fail-closed (`NotYet`); no CUDA async-pipeline, long-context, sampling, quality, performance or production claim. Tested workspace 1,338/0/144. See [FC-ASYNC-04 evidence](docs/research/FC_ASYNC_04_MOE_RUNTIME_READINESS_AND_FIRST_REAL_INFERENCE_2026-12-23/README.md).

> **Generic GPU/MoE execution and first CUDA NemoChonk inference (2026-12-23):** `ramforge serve --device gpu --gpu-auto-layers --gpu-expert-residency` executes NemoChonk through an architecture-capability/metadata/policy-driven partial-CUDA path with actual-device-memory admission and callback-scoped expert residency over forgeCORE provider async H2D jobs (MXFP4 added additively to forgeCORE; native pin/manifest unchanged). On the 53.38 GB target, auto placement selected 4/41 layers (37–39 + output) within observed free VRAM; native model/context/compute = 2.970 GB within admission; scheduler proof shows layer-37 `ffn_moe_up/down/topk/out` `MUL_MAT_ID` nodes on CUDA0; 200 provider async jobs (334,233,600 B), 10 publication groups, 200 native consumptions, `copied_bytes=0`, zero outstanding/pending at unload; outputs matched bounded CPU reference (`[1] → [1035,1032] "# "`, `café naïve — résumé` → `[1266,1035] "\n\n#"`) in two fresh RTX runs. DeepSeek-Coder-V2-Lite same-path regression passed (8/28 layers, 1,890 provider jobs, 0 failures, clean unload). Workspace 1,354/0/148 (CUDA-linked); **no full-GPU/long-context/multi-sequence/sampling/overlap/performance/production claim; manual validation NOT TESTED; general/unbounded `nemochonk` remains NotYet.** See [FC-ASYNC-05 evidence](docs/research/FC_ASYNC_05_GENERIC_GPU_MOE_EXECUTION_AND_EXPERT_RESIDENCY_2026-12-23/README.md).

> **Bounded ExecutionSession protocol over the local service (N4.1, 2026-12-28):** `ramforge serve --stdio` now exposes a single-active-session `ExecutionSession` lifecycle/budget protocol reusing existing N3.2 session machinery: `session_open`, `session_status`, `session_request`, `session_reset_context`, `session_release_mapping_pages`, `session_complete`, `session_cancel`. Session policy (`max_requests` 1..=4096 protocol bound, optional total generated tokens, session duration, resource guard thresholds, context reuse) and request-level bounded guards/limits/timeouts are both enforced; every response carries `ExecutionSessionBudgetStatus` (remaining request/token/duration budgets, configured resource limits, attempts/rejections, state and `exhaustion` reason) from a read-only `budget_status()` method; exhausted budgets are never silently reset. Explicit completion/cancellation unloads through existing `ExecutionSession::unload`, reports cleanup verification (`session_cleanup_failed` on errors/residual), returns the terminated service to direct mode and invalidates the old session ID. Session IDs are monotonic; missing/invalid IDs, invalid transitions, duplicate opens and session admission rejections use typed error kinds/codes; while a session is active, mutating direct commands (`load`, `session`, `unload`, `stage_*`, `generate`, `generate_bounded`, `release_mapping_pages`) fail closed with `session_active` while read-only inspection and cooperative `cancel` remain available. N4.0/N4.1 behavior is unchanged for clients that never open a session. Post-publication validation campaign (2026-12-28) compile-verified and validated N4.0+N4.1 on the dense CPU fixture, JSON-lines protocol and workspace: fixed a genuine N4.1 `lookup_session` borrow error (`441a3e5`), workspace **1,405 passed / 0 failed / 160 ignored**, fixture suites bounded 3/0 + session 8/0 + prefix reuse 1/0 + cancellation 1/0, JSON-lines **124/124** assertions (N4.0 37, N4.1 87), Clippy exit 0 (184 warning lines pre-existing classes), native verifier exit 0, pins unchanged; GPU/CUDA/NemoChonk/DeepSeek/hardware validation and live cleanup-failure injection remain **Deferred / Not tested**. Implementation commit `1190397b`; contract `docs/SERVICE_PROTOCOL.md`; reports `docs/research/N4_1_BOUNDED_EXECUTIONSESSION_PROTOCOL_2026-12-28/README.md` and `docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/README.md`; issues #58/#59. No provider/native/Studio change, concurrent daemon, network transport, persistent session or performance/hardware claim.

> **Reproducible bounded request contract and local service exposure (N4.0, 2026-12-28):** RAMforge now exposes the structured bounded-generation contract over the local JSON-lines service and adds optional reproducible sampling/stop controls across single, bounded, session-campaign and service paths. Post-publication validation campaign (2026-12-28) compiled and validated N4.0+N4.1 (workspace 1,405/0/160, dense CPU fixture bounded/session/prefix/cancellation suites, 124 JSON-lines checks; N4.0 JSON-lines 37/37) with one N4.1 borrow fix (`441a3e5`); GPU/CUDA/NemoChonk/DeepSeek/hardware validation remains **Deferred / Not tested** (see `docs/research/N4_0_N4_1_VALIDATION_CAMPAIGN_2026-12-28/`). Added additive `GenerationControls`/`generate_with_controls`/`generate_from_tokens_with_controls` (optional per-request `seed` selecting a dedicated `StdRng` for non-greedy sampling; greedy remains argmax; default thread-local RNG unchanged; max 64 explicit `stop_tokens` honored after EOS and not emitted; `GenerationStats.sampling_seed` serde-default), optional `seed` on `BoundedGenerationRequest`/`BoundedGenerationReport`/`SessionCampaignRequestSpec` and `requested_seed` on `SessionRequestRecord`; JSON-lines request fields (`seed`, `stop_tokens`, bounded-only guard fields) on `serve --stdio`; new `generate_bounded` command returning a full structured bounded report with `done`/`cancelled`/`error` terminal events; new `release_mapping_pages` command; and opt-in `serve --prefix-reuse`. Legacy `generate` rejects bounded-only fields fail-closed; existing commands/defaults/single-context behavior and provider/native pins remain unchanged; no concurrency/daemon/network/string-stop/grammar/provider change or runtime/performance claim is made. Implementation commit `00bab95d`; report `docs/research/N4_0_REPRODUCIBLE_BOUNDED_REQUEST_CONTRACT_AND_LOCAL_SERVICE_EXPOSURE_2026-12-28/README.md`.

> **Predictive residency, cache efficiency and sustained throughput (N3.9, 2026-12-27):** RAMforge adds an opt-in generic working-set-first MoE cache placement priority, observed reuse-distance/recency/physical-read cache analytics, and a documented prefetch/prediction investigation. Re-analyzing published evidence: the N3.8 external managed cache held 66 experts / 220,594,176 B (41.08% of 512 MiB) with 0 evictions and 82.63% hit rate; FC-ASYNC-12's native host cache admitted 801,743,232 B (238 slots) against a 942,538,752 B (282-slot) one-token working-set target (44 slots short), with native diagnostic decode hit rates 37.42%/42.48% on 8+32/8+64 versus 0.36–5.56% on prompt-heavy workloads. A bounded actual-NemoChonk trace benchmark (128 MiB cache, 16 tokens/448 windows, CPU/disk exploratory) found no net prefetch value: demand-only/recent-reuse/frequency 0 hits and lookahead only 12/4,480 hits with no net I/O reduction, so no runtime prefetch was added. New `--gpu-moe-cache-priority balanced|working-set-first` (default `balanced` unchanged; hard 25% non-expert device-byte floor; fail-closed validation) may trade additional lower MoE-only layers to complete the working-set cache target within recorded free VRAM; actual NemoChonk metadata at 3,722,772,480 B free selects F24/MoE-only 3..23/801,743,232 B for balanced and F26/MoE-only 3..25/942,538,752 B (target completed, non-expert fraction 4,734 bps, projected total 3,655,863,680 B) for working-set-first. New analytics report reuse events/reused experts/reuse-distance sum/max/mean and buckets 1/2–4/5–16/>16, physical demand bytes and per-entry recency/reuse distance; N3.8 adaptive pending-depth policy is preserved unchanged (static default). **GPU hardware validation is Deferred / Not tested:** the user's Satisfactory game held ~2.0–2.1 GiB VRAM and concurrent FC-ASYNC-13 records the user's no-interruption/VRAM-release direction; no NemoChonk/DeepSeek/external-GPU/CUDA-fixture hardware run or GPU performance/lifecycle/output-parity claim was made. Final-tree CPU/unit/metadata/fixture validation: workspace **1,399 passed / 0 failed / 160 ignored** (48 suites), dense session 7/7, bounded 3/3, matrix 3 trials identical `[253,5347,273,253]`/`" the capital of the"`, actual-model metadata test pass, CLI fail-closed, Clippy exit 0 (181 warning lines/176 located), native verifier exit 0, artifacts unchanged; Hub RAMforge #55 Done, provider/native unchanged, forgeCORE #20/#19 open. No production/quality/manual claim (manual validation NOT TESTED). See [N3.9 evidence](docs/research/N3_9_PREDICTIVE_RESIDENCY_CACHE_EFFICIENCY_AND_SUSTAINED_THROUGHPUT_2026-12-27/README.md).

> **Practical NemoChonk inference & mixed-placement assurance — fail-closed hardening; GPU validation DEFERRED (FC-ASYNC-13, 2026-12-27):** on FC-ASYNC-12 public `main` `f2d6def`, generic hardening in `gpu_execution.rs`/`inference_service.rs` makes `verify_host_resident_expert_residency` fail closed for empty expected tensor sets (previously vacuous `verified=true`) and validates MoE-only host non-expert tensor discovery count against admitted offloaded-layer accounts before pattern/build verification; no placement/throughput/cache/API/model-specific changes. Automated validation passes (targeted `gpu_execution::tests` 16/0; full CUDA-linked workspace **1,398 passed / 0 failed / 159 ignored**; check/clippy 181 warning lines/0 errors; scoped fmt/diff/native verifier clean); `qwen4exp` remains rejected pre-load by capability gate; DeepSeek remains registered MoE target. **All FC-ASYNC-13 GPU-dependent validation — NemoChonk practical prompts/long generations (128/256+ tokens), sampling, repeated requests, context-limit/context-growth, mixed-placement live verification, VRAM/host margins and low-VRAM fallback, DeepSeek/external live regressions, lifecycle/unload hardware, performance comparisons and manual validation — is DEFERRED / NOT TESTED** at user direction while gaming occupies the RTX 3050; no practical inference readiness, performance or production claim. Consolidated deferred-campaign requirements DV-01..DV-10 and prepared request sets/analyzer archived with the report. See [FC-ASYNC-13 evidence](docs/research/FC_ASYNC_13_PRACTICAL_INFERENCE_AND_DEFERRED_VALIDATION_2026-12-27/README.md).

> **Evidence-driven adaptive execution and residency optimization (N3.8, 2026-12-25):** RAMforge adds a logits-observation fast path with validated greedy-argmax reuse, factual working-set/peak-resident residency intelligence for the RAMforge-managed external expert cache, and an opt-in bounded adaptive provider-async pending-depth policy. On a controlled interleaved paired dense-fixture A/B (3 pairs), Performance requests fell **47.38→24.70 ms (-47.9%)**, decode observation **22.75→4.07 ms (-82.1%)**, observation overhead **24.02→5.26 ms (-78.1%)** and throughput rose **87.33→173.26 tok/s (+98.4%)** while provider decode wrapper moved only -3.3% and preflight/pipeline bookkeeping stayed negligible; Full requests fell **116.97→96.81 ms (-17.2%)**, with identical outputs/token IDs/checksums and clean reset/unload. `ExpertCacheStats`/`PipelineCacheSummary` now report observed unique-demand experts/bytes, peak resident bytes and working-set capacity pressure; NemoChonk external execution observed **66 experts / 220,594,176 B (41.08% of 512 MiB) / peak 220,594,176 B / evictions 0**, so speculative prefetch was not added; native MoE-cache runtime telemetry remains unavailable/null (never zero). New `AdaptiveResidencyPolicy` (`--gpu-adaptive-residency`, external strategy only, disabled by default, bounds 2..=16, 64-job hard ceiling; ceiling also clamped by admitted staging bytes/slice/window items) grows only on observed non-blocking completion reaping with no blocking/failure deltas and shrinks on blocking/failure; request/admitted/static/runtime-selected/provider-proof/residual states remain distinct. Final-tree hardware campaign: NemoChonk 5 strategies ×2 and DeepSeek 2×2 plus 4 lifecycle runs all exited 0/no breach/clean unload; NemoChonk external static vs adaptive both 760/760 jobs/38 publication groups/trial with identical outputs; adaptive grew 4→8→16 (2 steps/38 windows), cut progress polls/reaped 608→172 with 0 blocking drains, staging peak 6,684,672→26,738,688 B (<67,108,864 B limit), cache hits 314/misses 66/evictions 0, but wall time (123.60/47.05 vs 55.88/47.54 s under shared-host variation) was **Inconclusive** — static remains default and no universal speedup claim is made. DeepSeek CPU/GPU divergence remains deterministic/parity Inconclusive; native cache telemetry and transfer/compute overlap remain unsupported; no auto tuning or silent fallback. Verification: workspace **1,393 passed / 0 failed / 159 ignored** (48 suites), session fixture 7/7, bounded 3/3, staging 12/12, callback failure injection 1/1, static progress drain 1/1, adaptive drain 1/1, external async regression 6/6, full ignored cuda file 3 pass + 1 pre-existing `qwen2moe` service-gate failure, Clippy exit 0 (180 warning lines/175 located), scoped fmt clean except verified pre-existing drift, native verifier exit 0, artifacts unchanged; Hub RAMforge #53 Done in Project #6, forgeCORE #20/#19 open. No provider/native/artifact change, no overlap/auto-tuning/parity claim; manual validation NOT TESTED. See [N3.8 evidence](docs/research/N3_8_EVIDENCE_DRIVEN_ADAPTIVE_EXECUTION_AND_RESIDENCY_OPTIMIZATION_2026-12-25/README.md).
> **Sustained-decode diagnosis and auto-balanced MoE-only device layers + decode working-set cache (FC-ASYNC-12, 2026-12-25):** post-FC-ASYNC-11 sustained decode on NemoChonk/RTX 3050 was dominated by CPU-layer mmap/page-fault storage (native trace: ~129.8 direct-I/O misses and ~0.434 GB direct I/O/token vs ~0.716 GB/token CPU/mmapped storage; elapsed correlation 0.86 CPU storage vs 0.26 direct GPU misses; Btrfs read-ahead faulted ~8.4 MB per ~1.67 MB CPU expert slice, ~5×; fadvise no gain, MADV_RANDOM catastrophic, MADV_SEQUENTIAL blew storage to 116.95 GB). RAMforge-only generic change keeps the native device suffix so all 28 routed layers use the native GPU MoE cache (38 device layers: MoE-only 3..23 via exact `tensor_buft_overrides` non-expert host tensors, full 24..39 + output), with a generic one-token layout-group working-set retention target (942,538,752 B target, 801,743,232 B admitted at 3.72 GB free; native 28 layers/238 slots; bound 16) and post-load host-tensor verification. Final binary `c1ce8d05...` (baseline `6ea8d97c...`): clean cold 8+32 decode 2 baseline+2 candidate runs prompt **2.929→1.968 s (-32.8%)**, decode **15.604→10.785 s (-30.9%)**, **1.987→2.877 tok/s (+44.8%)**, steady median **0.435/0.445→0.318/0.342 s**, storage P+D 36.87→21.91 GB, anon 919→875 MB; 8+64 decode **2.061→2.880 tok/s (+39.7%)** (decode 30.57→21.88 s, steady p90 0.443/0.646→0.370/0.365 s); 62+8 prompt 16.54→13.00 s (-21.4%)/CPU -27.7% (decode neutral), 132+8 prompt -4.4%/CPU -21.4% (decode neutral, storage +20.9% native direct I/O), 532+16 prompt 220.35→105.43 s (-52.2%), CPU -68.9%, storage -45.0%, decode 6.23→5.93 s; DeepSeek 28/28 layers/cache 984,023,040 B/78+91 slots/338 hits/910 misses/outputs identical; external 4/41 layers/cache 0/outputs/clean unload preserved; fail-closed batch 17/64, explicit cache 1/261/262 MiB, explicit 38 layers, auto-tiny fallback and low-memory/full-placement tests; clean unload mappings 4→0. Output caveat: synthetic 8+32/8+64 greedy candidate deterministically emits `26-27-28-29-30.` matching FC-ASYNC-11's earlier reference while current 24-layer baseline emits `26-27-28-29.` at one near-tie token; all other workload outputs match baseline exactly. Validation: `gpu_execution::tests` 16/0; pre-merge full CUDA-linked workspace **1,394 passed / 1 known unrelated N3.2 VmSwap flake / 158 ignored** (isolated rerun pass, explicitly not fully passing); merged with concurrent N3.8 (`f6b93ee`) full workspace **1,398 passed / 0 failed / 159 ignored**, check/clippy/scoped-fmt/native verifier (full CUDA) exit 0; pins/artifacts unchanged; no production/quality/manual claim (manual validation NOT TESTED). See [FC-ASYNC-12 evidence](docs/research/FC_ASYNC_12_SUSTAINED_DECODE_MOE_BALANCED_PLACEMENT_2026-12-25/README.md).

> **Execution-path bottleneck measurement and shared-slot MoE-cache floor (FC-ASYNC-11, 2026-12-25):** cold NemoChonk prefill/decode on RTX 3050 is storage-bandwidth-bound (22 baseline GPU layers left 13 routed + 19 transformer layers on CPU; 62-token prompt read 68–75 GB in 26–28 s at ~1.2 CPU cores and ~11–13% average GPU utilization; graph splits 228→18 via existing `--no-op-offload` reduced launches 1,916→188 and stream syncs 9,127→1,161 but wall time stayed flat). RAMforge-only generic change in `gpu_execution.rs` derives native MoE-cache layout groups from GGUF routed-tensor geometry and replaces the partial-placement routed-layer floor with the native shared-slot per-layer floor, with a group-aware ubatch bound and full-placement cache-retention rule (DeepSeek keeps exact 984,023,040 B / 78+91 slots / 338 hits / 910 misses). On NemoChonk auto cache **501,350,400 → 274,071,552 B** (149→81 native slots) frees VRAM for **22→25 GPU layers** (15→17 routed GPU, 13→11 routed CPU); observed GPU 3,413,393,280→3,438,508,288 B within admission, anon peaks 940.9–943.5→929.5–931.2 MB. Cold 62-token prompt + 8 decode, 4 interleaved pairs: prompt **27.10→19.36 s (-28.6%)**, decode **3.77→2.80 s (-25.8%)**, total storage **79.65→54.89 GB (-31.1%)**; 132+8: prompt **36.72→28.28 s (-23.0%)**, total storage **95.76→73.04 GB**; 532+16 sequential pair: prompt **278.75→230.88 s (-17.2%)**, decode **9.31→7.59 s (-18.4%)**; identical greedy outputs, clean unload 4→0. Candidate native direct I/O is higher (19,947.38 vs 16,772.62 MiB; hit 1.42% vs 7.68%) and a 32-token decode-heavy check was neutral/slightly slower, so the claim is cold prompt + short-generation acceptance runs, not sustained decode throughput. DeepSeek 2-pair regression identical; external-device strategy 4/41 layers/zero cache/outputs/clean unload preserved; batch 17/64 and explicit tiny cache fail closed and explicit 262 MiB cache admits 25 layers; workspace **1,389 passed / 0 failed / 155 ignored** across 48 targets on the FC-ASYNC-11 code tree (post-merge with concurrent N3.7 `f12c7d1`: 1,389 passed / 1 known unrelated N3.2 VmSwap flake / 158 ignored, isolated rerun passed; explicitly not fully passing), check/clippy/scoped-fmt/native verifier (full CUDA check) exit 0; no native/forgeCORE edit or model-name/fingerprint logic; no production/quality/manual claim (manual validation NOT TESTED). See [FC-ASYNC-11 evidence](docs/research/FC_ASYNC_11_EXECUTION_PIPELINE_CACHE_FLOOR_2026-12-25/README.md).

> **Bounded host-side MoE-cache lookup ubatch and host-expert access investigation (FC-ASYNC-10, 2026-12-25):** RAMforge now admits the native MoE cache's host-side slot-map lookup path for prompt/ubatch sizes above the 8-token in-graph window up to a bounded **16 tokens** (`HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS`), deriving the bound from cache budget and metadata expert geometry and preserving fail-closed behavior above 16, auto/explicit cache budgets, placement, headroom, residency verification, failure retention and clean unload; native/forgeCORE pins and artifacts unchanged. On NemoChonk RTX 3050, cold 62-token prompt + 8 greedy decode at context 8,192/threads 2 with existing `--batch 16 --ubatch 16` vs `--batch 8 --ubatch 8` deterministically cut native GPU-cache direct I/O **16,772.62 → 12,240.00 MiB (-27.0%)** and process `rchar` **17.63 → 12.86 GB (-27.1%)** with auto cache 501,350,400 → 541,458,432 B (149→161 slots), 22 layers, observed GPU 3,413,393,280 → 3,459,399,680 B within admission, identical greedy IDs/text, and clean unload 4→0; initial paired runs observed 22–37% lower prompt/guard elapsed/CPU, but a later confirmation pair on final build `5a5ae722...` under changed host page-cache state did not reproduce wall/CPU/storage gains (while I/O-byte reductions held exactly), so no guaranteed speedup/decode claim is made. DeepSeek validated with identical outputs in both native direct-I/O-on (batch16 direct I/O -18.1%) and direct-I/O-off host states (slower batch16; native heuristic unchanged); external-device strategy 200/200 provider jobs/0 failures, explicit 256 MiB cache semantics, and ubatch17 fail-closed rejection passed. Negative evidence rejected WILLNEED prefetch, `MADV_RANDOM`/`FADV_RANDOM`, ubatch>16 and cache-enlargement-only approaches. workspace **1,388 passed / 0 failed / 155 ignored** across 48 test targets on the final tree, check/clippy/scoped-fmt/native verifier (full CUDA check) exit 0; no production/quality/manual claim (manual validation NOT TESTED). See [FC-ASYNC-10 evidence](docs/research/FC_ASYNC_10_HOST_EXPERT_ACCESS_AND_CACHE_EFFICIENCY_2026-12-25/README.md).

> **Performance diagnosis and auto MoE-cache placement (FC-ASYNC-09, 2026-12-24):** profiling on the RTX 3050 target showed CPU-resident routed layers and their mmap/block-I/O dominate prefill/decode, not the native GPU MoE-cache direct-I/O reader alone. RAMforge now derives the host-resident MoE cache budget from metadata geometry and batch/ubatch slots: `GpuExecutionPolicy::moe_cache_bytes_auto` (serde default false; explicit 256 MiB API default unchanged), `GpuExecutionPolicy` validation, `GpuExecutionAdmissionDecision.moe_cache_bytes_auto`, CLI `--gpu-moe-cache-auto` (default when no explicit `--gpu-moe-cache-mib` is supplied; both flags mutually exclusive; external residency never auto). On the final binary (`ff75f832...`), paired 62-token prompt + 8 greedy-token runs at context 8,192 / batch=ubatch=8 compared explicit 1 GiB cache (17 layers / 11 routed) against auto (22 layers / 15 routed / 501,350,400 B): identical greedy IDs/text; prompt **27.04 / 19.17 s vs 49.18 / 37.31 s**, decode **3.50 / 2.62 s vs 7.18 / 5.04 s**, CPU **50.2 / 35.1 s vs 97.3 / 71.9 s**, total storage **60.1 / 44.3 GB vs 94.2 / 79.4 GB** while native direct I/O doubled **16,772.62 vs 9,278.81 MiB** (hit 7.68% vs 32.71%), observed GPU **3,413,393,280 vs 3,521,282,560 B** within admission, peak anonymous 940.8–955.0 MB below host requirements, clean unload 4→0. Long-context validation: 532-token prompt + 16 decode **225.937 s + 4.937 s** with identical 16 IDs/text to FC-ASYNC-08's 1 GiB run (secondary non-paired comparison; 132-token 26.753 s + 2.154 s); a low-free-GPU run auto-selected 17 layers / 367,656,960 B cache. DeepSeek auto selected 28/28 layers / 984,023,040 B with deterministic repeat; external-device strategy stayed auto=false at 4/41 layers with 200/200 provider jobs and 0 failures; all successful runs clean unload; CLI fail-closed checks pass. Host load was noisy (5.9–9.0) and these are paired observations, not a quiet-host benchmark. Workspace **1,380 passed / 1 known unrelated N3.2 VmSwap failed / 154 ignored** (explicitly not fully passing; isolated rerun passed); check/clippy/scoped-fmt/native verifier exit 0; provider/native/artifact pins unchanged; no quality/production/manual claim (manual validation NOT TESTED). See [FC-ASYNC-09 evidence](docs/research/FC_ASYNC_09_PERFORMANCE_DIAGNOSIS_AND_AUTO_MOE_CACHE_PLACEMENT_2026-12-24/README.md).

> **Long-context MoE decode and practical inference (FC-ASYNC-08, 2026-12-24):** on the RTX 3050 target, `ramforge serve --device gpu --gpu-auto-layers --gpu-expert-residency --gpu-moe-cache-mib 1024 --context 8192 --batch 8 --ubatch 8` prefilled a **532-token real prompt** and decoded **16 tokens** (`stop_reason=max_tokens`, coherent cue continuation), with observed GPU buffers **3,521,282,560 B** within admitted projection (17/41 layers, 11 routed layers host-resident, 1,023.19 MiB native MoE cache / 320 slots), guard peak GPU 3,785,359,360 B / min free 509,607,936 B, peak anonymous 955,162,624 B < 1,227,016,192 B host requirement, cache 33.03% and 69,273.94 MiB direct I/O, clean unload mappings 4→0/errors none; an earlier binary run of the same prompt produced the same IDs/text. Progressive 132-token prompt + 8 decode repeated identically in one process and a fresh process; `--context 256` with a 252-token prompt + 4 tokens stopped `context_length`; a 697-token prompt prefilled but sampled EOS (0 generated) and is recorded separately as prefill-only. Generic GPU sampling (`temperature`, `top_k`, `top_p`) is now enabled and validated (greedy and `top_k=1` deterministic; sampled continuations vary; invalid temperature rejected/recovered); DeepSeek 8/28 layers and external-device strategy (200/200 provider jobs) regressions pass. Workspace 1,373 passed / 1 known unrelated N3.2 VmSwap assertion failed / 153 ignored (explicitly not fully passing; isolated VmSwap rerun passed); check/clippy exit 0; pins unchanged; no quality/performance/production/manual claim (manual validation NOT TESTED). See [FC-ASYNC-08 evidence](docs/research/FC_ASYNC_08_LONG_CONTEXT_DECODE_AND_PRACTICAL_INFERENCE_2026-12-23/README.md).

> **Context accounting and bounded MoE-cache prefill batching (FC-ASYNC-07, 2026-12-23):** `ramforge` now splits validated hybrid context/state estimates by actual GPU-offloaded vs CPU layers for admission (`context_state_placement=hybrid_layer_split`, reporting device/host state bytes and raising the device compute allowance to at least device state), fixing both host under-billing (old 65,536-context contract 1.140 GB vs observed 1.308 GB anonymous; new host requirement 1.683 GB at 65,536, 2.186 GB at 131,072 and 3.197 GB at 262,144) and device over-billing. On NemoChonk the target loads with all 13 layers at 32,768/65,536/131,072/196,608 F16 contexts and 131,072 Q8_0+flash, and auto-selects 11 layers at 262,144; all admission/guard checks pass. Host-resident MoE prompt prefill is now bounded by a cache-geometry-derived in-graph ubatch limit (target **7 tokens**; `max_prefill_ubatch_tokens`, typed `PrefillBatchAboveMoeCacheLimit` rejection before native load): `--batch 7 --ubatch 7` produced identical greedy IDs to batch 1 across repeated requests and reduced 16-token prompt processing from 29.44 s→10.23 s and 13.61 s→5.21 s (direct-I/O/page-cache variability; not a benchmark claim), while `--batch 8 --gpu-layers 13` failed closed. A 64-token greedy request ran at ~0.995 decode tok/s with clean unload; DeepSeek-Coder-V2-Lite remained `full_model_conservative` at 8/28 layers with deterministic repeated output. Workspace 1,369 passed / 1 unrelated N3.2 VmSwap failure / 153 ignored (immediate lib rerun 1,059/0/4); check/clippy exit 0; provider/native pins unchanged; sampling, prefix reuse, multi-sequence/speculative/overlap and production claims excluded; manual validation NOT TESTED. See [FC-ASYNC-07 evidence](docs/research/FC_ASYNC_07_CONTEXT_AND_SUSTAINED_INFERENCE_LIMITS_2026-12-23/README.md).

> **Host-resident MoE expert memory, native device cache and sustained CUDA NemoChonk inference (2026-12-23):** `ramforge serve --device gpu --gpu-auto-layers --gpu-expert-residency` now defaults to generic host-resident routed-expert placement (`tensor_buft_overrides` to CPU/mmap) plus the native bounded MoE cache already in pinned `b13531`, removing the full ~1.71 GB layer-37 CUDA expert duplicate without a native change (forgeCORE pin additively exposes `host_resident_tensor_patterns` and `moe_cache_size`/`moe_cache_cpu_share`; FC-ASYNC-05 callback-scoped external-device strategy remains selectable as `--gpu-expert-strategy device-model-external-residency`). On NemoChonk auto placement increased **4 → 13/41 layers** (8 routed MoE layers host-resident: 16 tensors / 13.69 GB file-backed, verified not-CUDA; projected GPU model 15.73 GB → **2.04 GB**; native GPU model 1,945.17 MiB + 285.8 MB context incl. 255 MiB MoE cache = **2.3275 GB within admission**); scheduler proof shows `MUL_MAT_ID` nodes on CUDA0 reading `moe_cache.blk.36/37...` cache banks; outputs `[1] → [1035,1032]` and `café naïve — résumé` → `[1266,1035]` match CPU reference, sustained repeated 8/16-token generation is deterministic (`"# 2. Sınıf Hayat"`, `"\n\n# Café naïve — résumé\n\n## 1. Le café naïve"`), GPU max used **2.509 GB**, peak anonymous 0.88 GB < 1.14 GB host admission, clean unload (mappings 4→0, errors none); DeepSeek-Coder-V2-Lite same path kept 8/28 layers at **0.583 GB observed GPU** (from 3.012 GB) with deterministic sustained output. Full RAMforge CUDA-linked workspace **1,361/0/151**; provider CPU workspace **578/0/86**; no full-GPU/long-context/multi-sequence/sampling/overlap/performance/production claim; manual validation NOT TESTED; general/unbounded `nemochonk` remains NotYet. See [FC-ASYNC-06 evidence](docs/research/FC_ASYNC_06_HOST_RESIDENT_EXPERT_MEMORY_AND_SUSTAINED_INFERENCE_2026-12-23/README.md).

> **Night performance research (2026-11-27):** the outstanding 32B hybrid/staged/speculative plan now executes and verifies. Best measured 32B generation throughput is **0.7215 tok/s** (7B draft, K20, no-repack/no-prefetch, three runs) and 0.711 tok/s with a cache-stable 1.5B draft, up from 0.1087 tok/s ordinary under the current machine state. GPT-NeoX and DeepSeek2 inference were validated. The engine now measures whole-machine CPU, speculative position acceptance, target/draft forward time, and estimated-versus-observed memory. The 2 tok/s target is not reached: the measured ceiling is storage/cache bandwidth. See [NIGHT_PERFORMANCE_2026-11-27.md](docs/handoff/NIGHT_PERFORMANCE_2026-11-27.md).

> **Adaptive inference and resource management (2026-11-26):** RAMforge now separates model/backend capability resolution, conservative resource admission, bounded multi-objective calibration, and confirmed execution plans. `ramforge adaptive-plan` produces an explainable plan with budget, compatibility, risks, and evidence; `ramforge adaptive-apply --confirm` revalidates the model/environment, executes the plan, and reports each setting as verified, accepted, applied, rejected, or unknown from native readback. `ramforge adaptive-calibrate` runs a bounded candidate sweep and refuses to declare a winner from insufficient or noisy evidence. See [ADAPTIVE_2026-11-26.md](docs/handoff/ADAPTIVE_2026-11-26.md).

> **Model-agnostic profiling foundation (2026-11-26):** `ramforge inspect --json` now includes a structured model profile (architecture, dense/MoE, parameters, quantization mix, capabilities, expert accounting), and `ramforge recommend` combines model, hardware, and workload facts with optional measured performance records to advise placement, staged residency, and speculative K. Profiles are exact-match scoped by model fingerprint, hardware fingerprint, backend/device, and workload; nothing is applied automatically. See [PROFILING_2026-11-26.md](docs/handoff/PROFILING_2026-11-26.md).

> **Overnight 32B campaign (2026-11-26):** speculative decoding is now integrated into `InferenceService` and the benchmark path and works with `--residency auto`. On the 32B model, a controlled 16-token run improved from **0.2145 tok/s ordinary auto-residency to 0.5540 tok/s with a 7B draft, K=12 (2.58x)**, with identical output token IDs; process-wide reads fell from 132.6 GB to 53.3 GB. TTFT rises from 7.3 s to 18.7 s because the first output waits for verification. See [OVERNIGHT_32B_CAMPAIGN_2026-11-26.md](docs/handoff/OVERNIGHT_32B_CAMPAIGN_2026-11-26.md).

> **Speculative decoding milestone (2026-11-25):** `ramforge run TARGET.gguf --draft-model DRAFT.gguf --draft-tokens 8` now implements greedy speculative decoding with multi-token target verification and KV rollback. The target reads 17-19 GB per verification batch regardless of batch size, reducing reads per evaluated token from ~17.4 GB at K=1 to ~1.16 GB at K=16. On Qwen2.5-Coder-32B Q4_K_M, 8 tokens improved from 72.86 s (0.110 tok/s) to 43.17 s with a 1.5B draft (0.185 tok/s, 1.69x) and 36.93 s with a 7B draft (0.217 tok/s, 1.97x); a controlled 16-token run improved from 137.62 s to 46.77 s (0.342 tok/s, 2.94x), all with byte-identical greedy output. The path is greedy-only and CPU-target-only; non-greedy sampling, static GPU target placement, and combined dynamic staging plus speculative decoding are explicitly rejected or unimplemented. See [SPECULATIVE_DECODING_2026-11-25.md](docs/handoff/SPECULATIVE_DECODING_2026-11-25.md).

> **Dense overflow milestone (2026-11-25):** `--residency auto` now enables bounded staged-layer residency only when the model exceeds the planning RAM budget and a GPU backend exists. On Qwen2.5-Coder-32B Q4_K_M (19.85 GB, RTX 3050 4 GB), this measured 0.0982 → 0.1226 decode tok/s (+24.8%), 11.45 → 9.00 s TTFT, and 13-32% fewer per-forward storage reads. The report adds per-token storage/fault instrumentation, PSS and model-mapping residency, and documents negative results: hybrid static+staged was slower, largest-first selection was inconclusive, and staged-page release freed zero bytes. Dense overflow remains storage-bound at ~0.12 tok/s. See [DENSE_OVERFLOW_2026-11-25.md](docs/handoff/DENSE_OVERFLOW_2026-11-25.md).

> **MoE routing milestone (2026-11-25):** `ramforge run --backend forgecore --routing-observe` now captures actual per-token expert ids from the native `ffn_moe_topk` tensor on CPU, without changing native code or output. A 64-token DeepSeek-Coder-V2-Lite run observed 1,639 complete decode selections: 25.79% consecutive-token overlap, 6.16 reuse distance, and 1,457 of 1,664 layer-expert pairs touched. The result shows that the ~1.73 GB per-token active estimate is not a workload working set; cache simulations reach 27.7%/53.9%/76.7% LRU hit rates at 256/512/1,024 global expert slots. Expert-granular movement and prefetch remain blocked by the pinned native API; one-token-ahead prefetch of the previous active set would waste ~74% of ~893 MB per token. See [MOE_EXPERT_RESIDENCY_2026-11-25.md](docs/handoff/MOE_EXPERT_RESIDENCY_2026-11-25.md).

> **Execution-core milestone (2026-11-25):** DeepSeek2 MoE execution is now validated through `--backend forgecore`, including a 24-token chat run and an opt-in real-model test. Context configuration now forwards KV cache dtype (F32/F16/Q8_0/Q4_0), flash attention, batch, micro-batch, sequence count, and offload flags; native KV allocation matched the planner exactly on Qwen2.5-7B (939.5/499.1/264.2 MB at 16k for F16/Q8/Q4). `run` no longer hard-codes one thread and now accepts `--gpu-layers`. Static GPU offload can be combined with dynamic staging; Qwen2.5-7B measured 11.3-14.8 decode tok/s with 8 static + 8 staged layers versus 7.83 CPU+staging and 9.16 hybrid-only. Benchmarks create one context and reuse it (Qwen setup 2.87 s → 0.91 s over three runs) and report per-run storage reads and faults. The earlier 2.9 GB/7.58 GB DeepSeek figures are superseded: full-file routed experts are 9.53 GB and a 32-token run reaches 9.43 GB RSS. See [INFERENCE_CORE_OPTIMIZATION_2026-11-25.md](docs/handoff/INFERENCE_CORE_OPTIMIZATION_2026-11-25.md).

> **CPU node-dispatch observation (2026-10-31):** RAMforge now exposes an opt-in CPU dispatch observer through forgeCORE. It publishes one event from worker 0 before each non-empty, compute-enabled node enters its kernel, with model/context/execution identity, node/op names, declared source names, bounded event storage, and explicit overflow accounting. This is dispatch-start evidence only—not proof of a physical tensor read, page fault, I/O, kernel completion, residency, or release safety. Source-name correlation is exact-and-unique; unmatched events remain unattributed. See [GRAPH_SAFETY.md](docs/handoff/GRAPH_SAFETY.md).

> **Targeted residency observation and controlled cache validation (2026-10-30):** RAMforge now samples selected prefetch resources first within a bounded `mincore()` page budget, reports selected versus general coverage separately, deduplicates overlapping pages, and preserves partial/unknown coverage. A safe benchmark mode creates an isolated model copy, uses `POSIX_FADV_DONTNEED` only on that copy, verifies page-cache state with `mincore`, and labels controlled, warm, partial, unknown, and failed preparation distinctly. Before-access residency remains unavailable without a native access callback, so eviction-before-use and causal benefit stay unknown. See [PREDICTION.md](docs/handoff/PREDICTION.md), [MEMORY_ACCOUNTING.md](docs/handoff/MEMORY_ACCOUNTING.md), and [BENCHMARKS.md](docs/handoff/BENCHMARKS.md).
>
> **Predictive residency (2026-10-30):** RAMforge now has a deterministic predictive staging layer over validated profiles: bounded confidence-ranked predictions, high-confidence staging and medium-confidence speculative prefetch, explicit budget/admission decisions, feedback history, and a deterministic simulator. Prediction is advisory only; `release_authorized` is always false and release still requires the native quiescence gate. See [PREDICTION.md](docs/handoff/PREDICTION.md).
>
> **Native lifetime contract (2026-10-30):** forgeCORE now exposes the pinned native execution-quiescence/ownership contract: model/context instance identities, execution generations, active/in-flight contexts, a point-in-time quiescence observation, and a non-blocking release gate that returns `EBUSY` while any context has asynchronous compute in flight. RAMforge binds that contract into its planner and lifetime state machine, persists validated execution profiles, and reports the contract facts. Intra-decode eviction remains unsupported because synchronized completion is still not proof of future reuse. See [GRAPH_SAFETY.md](docs/handoff/GRAPH_SAFETY.md).
>
> **Graph-aware residency (2026-10-25):** RAMforge now builds a unified model-scoped memory ledger, execution profiles from bounded graph traces (with validated optional persistence), deduplicated bounded staging plans, and deterministic `conservative`/`memory-bound`/`reuse-aware` policy profiles in addition to `off`/`observe`/`active`. Operation reports include explicit provenance, reconciliation, requested versus native-accepted versus observed bytes, timing, and an output fingerprint; `--residency-report-json PATH` emits schema version 1. Release mutations remain restricted to the post-operation safe boundary. Intra-decode eviction is still unsupported because the pinned callback does not prove resource lifetime. See [MEMORY_ACCOUNTING.md](docs/handoff/MEMORY_ACCOUNTING.md), [GRAPH_SAFETY.md](docs/handoff/GRAPH_SAFETY.md), and [BENCHMARKS.md](docs/handoff/BENCHMARKS.md).
>
> **GPT-NeoX/Pythia execution and enforced budgets (2026-10-25):** `gptneox` GGUFs are executable through the explicit `--backend forgecore` path, which delegates to the pinned llama.cpp/ggml implementation. The legacy RAMforge executor still rejects the architecture before reading weights, with an actionable error naming the required backend; it never falls back or approximates GPT-NeoX math. Real Pythia-70M Q8_0 runs match the native tokenization and greedy continuation, and an independent NumPy forward pass confirms the final-token logits (top-1 exact, cosine similarity 1.000000046). The 20B GPT-NeoX GGUF (13.13 GB tensor bytes) now executes under an 8 GiB hard cgroup v2 cap with `--enforce-ram --no-repack --no-prefetch`: 7.64 GiB of the model mapping resident at the end-of-run sample, 7,979 limit events, no OOM kill, and one greedy token ` Paris` in 7.72 s. The same 8 GiB run with prefetching took 16.94 s. This is out-of-core execution under a kernel-enforced cap, not a throughput or quality guarantee. See [Enforced host-memory budgets](#enforced-host-memory-budgets-cgroup-v2).
>
> **Usable Out-of-Core Inference:** `ramforge run` now streams decoded assistant text to stdout with UTF-8 byte-token accumulation. Optional `--profile` reports measured GGUF I/O, layer load/compute/release, quantized/F32 matvec, allocation, sampling, token latency, bytes read, and peak managed memory. `--memory-report` separates RAMforge-managed memory, process RSS, and system memory. `ramforge support` exposes the architecture/quantization registry; qwen35 remains inspectable/plannable but intentionally not executable.
>
> **Milestone 7.2 Status (Fast Float Load):** F32 tensor payloads now read directly into their final `Vec<f32>` allocation without a raw-byte intermediate, destination zero-fill, or little-endian per-element decode loop on little-endian hosts. Full tensors and streamed F32 chunks/rows use the direct path; the truthful load charge is now 1× file bytes. F16/BF16 remain decoded F32 with their 3× load transient, and quantized representations are unchanged.
>
> **Milestone 7.1 Baseline (Accounting Hardening):** Resident persistent tensors establish their full load-transient charge **before** file I/O, settle atomically to the actual owned representation, and roll back all startup charges on failure. At M7.1 the load factors were quantized 1×, F32 2×, and F16/BF16 3×; M7.2 supersedes only F32 with its direct 1× representation. The 25% retention policy uses decoded/compact resident bytes rather than file bytes. Final hidden state is caller-owned under a lifetime-matched `tmp:hidden` charge.
>
> **Milestone 6.1 Baseline (Correctness & Accounting Fixes):** `generate()` is cleanly repeatable on one engine (explicit KV reset + failure-proof budget); RoPE uses the correct llama/qwen2 **half-split** pair convention; F16/BF16 resident RAM is booked at its true decoded size (4 B/elem, with a 3×-file-byte load transient); qwen2 Q/K/V biases are loaded, budgeted, validated (all-or-none + exact shape), and applied after the projections. The historical M6.1 baseline was verified by 132 synthetic tests; current validation is summarized below.
>
> **GPU milestone status (2026-11-21):** CUDA is compiled and physically validated on the RTX 3050 Laptop GPU (SM 86, 4 GiB VRAM, driver 620.70.06, CUDA 13.2.51). The CUDA backend registers, CUDA0 is enumerated, and real token generation succeeds with CPU, hybrid, and full-GPU placement. Native readback confirmed 8 effective layers (7 transformer + output) and 31 effective layers (30 transformer + output). Release measurements: CPU 240.70 tok/s, hybrid 289.13, full GPU 484.65; the instrumented session measured 252.53/317.56/488.09. GPU memory observability schema 3 reports native per-buffer model/KV/compute totals, per-layer tensor storage, device total/free/used, timestamps, and explicit unsupported counters. Native staging-buffer and private-stream transfer primitives are validated, and staged residency is dynamically replaceable within one live context. `llama_context_invalidate_graph()` quiesces backend work, destroys cached graph results and substituted source pointers, and resets scheduler mappings; only then may staged layers be evicted. The runtime now also supports bounded allocation reuse from a best-fit pool, a pending double-buffered slot, and asynchronous batch transfers on a low-priority stream. SmolLM2 pipeline cycles kept allocation count at 4 while reuse advanced 0→2→4→6→8; Qwen2.5-7B reused four buffers per cycle. Measured overlap hid 0.94–1.31 ms of SmolLM2 transfer inside 70–78 ms of compute and 85–109 ms of Qwen transfer inside 400–535 ms of compute. The overlap did not improve end-to-end latency (790.2 ms overlapped vs 728.1 ms synchronized over five Qwen cycles) because concurrent DMA reduced compute throughput. The runtime now also includes bounded hardware calibration and an adaptive transfer scheduler: it measures pinned/pageable bandwidth and chunking, explores synchronous and async paths with interleaved samples, and falls back to synchronous when no clear win exists. Profile hysteresis is 2% for Maximum Performance and 5% for Balanced; Background never prefetches. Smallest-first residency placed 8 Qwen2.5-7B layers (1,049,083,904 B) versus 7 ascending (989,857,792 B) and measured 6.418 vs 6.161 tok/s over five runs. Adaptive overlap still did not beat synchronous reliably. Host-side staging is now optimized: direct positional reads into pinned memory, exact GGUF range coalescing, cached tensor mappings, a bounded pinned pool and asynchronous host reads. Qwen four-layer host preparation fell from 276 ms (pageable copy) to 178 ms (direct coalesced), with read time 137→70 ms; async host reads lowered order-controlled five-cycle end-to-end medians from 728/758 ms to 687/691 ms (~7%). Split GGUF direct reads were byte-verified. The storage path now includes bounded multi-request direct reads with concurrency and outstanding-byte limits, plus explicit predictive prefetch accounting. Coalesced sequential reads remain fastest on this machine (59.9 ms vs 61.0/83.5 at concurrency 2/4), so they stay the default. Three prefetch cycles committed 15,040,512 bytes with no waste; abort accounting reports wasted bytes and hit-rate impact. Residency transitions can now be partial: shared active layers are preserved, only missing layers are read/transferred, and obsolete layers are removed in one validated native delta commit. Qwen [0-3]→[2-5] read/transferred 280/298 MB instead of 560/578 MB, preserved 280 MB, and cut transition median from ~82–88 ms to ~42–44 ms. Removal-only transitions transfer zero bytes. A bounded VRAM standby cache now retains recently removed layers. After the first transition in an alternating Qwen selection, subsequent transitions read and transfer zero bytes and complete in 0.2–1.2 ms while promoting two layers. A transition-history predictor handles repeat, alternating and constant-shift patterns. Profile thread defaults now use physical cores; Qwen staged five-run medians improved from 3.965/2.104 tok/s at 12 logical threads to 6.200/5.753 at 6 physical threads. CUPTI attribution is available through a project-local tracer; CUDA-graph kernel timestamps remain incomplete. Status: PARTIAL RESIDENCY + STANDBY VALIDATED — REPEATED TRANSITIONS ZERO-READ — PHYSICAL-CORE THREAD DEFAULT IMPROVES STAGED TPS. See [STAGING_ARCHITECTURE.md](docs/handoff/STAGING_ARCHITECTURE.md). A conservative Qwen2.5-7B Q4_K_M hybrid run with 12 layers generated coherent output at 9.30 tok/s. GPU load/placement failure is explicit with no silent CPU fallback. See [GPU_ENVIRONMENT.md](docs/handoff/GPU_ENVIRONMENT.md) and [LARGE_MODEL_EXECUTION.md](docs/handoff/LARGE_MODEL_EXECUTION.md).

> **Milestone 6 Status (Managed Out-of-Core Path):** The legacy inference path charges its named, RAMforge-managed allocations via scoped accounting helpers; the cache is budget-charged per entry; matrix layout is the explicit GGML/GGUF convention (no orientation guessing, no full-F32 fallbacks); logits use a single budget-charged buffer with a budget-aware chunked streamed projection; the KV cache grows chunk-wise without prefix copies; the F32 matvec hot path uses AVX2/rayon. CPU-only, llama/qwen2 dense models. GPU, MoE, HTTP not implemented. This ledger is not a process-RSS or OS-memory cap; allocator overhead, native/dependency allocations, page cache, and some legacy returned buffers remain outside it.

## Purpose

- GGUF parsing without loading payloads
- File-backed tensor access via `GgufDataSource`
- Checked RAMforge-managed allocation accounting via `MemoryBudget` (not an RSS or OS-memory cap)
- Bounded LRU cache via `BoundedCache`
- Real CPU inference with the retained legacy layer-streaming path
- Native quantized inference without full F32 expansion

### Memory-contract boundary

`MemoryBudget` is a RAMforge-managed logical ledger, not a process RSS cap or a hard operating-system memory limit. The first safe accounting tranche covers named persistent weights, decoded layer ownership, the generation KV cache (including old/new growth overlap), caller-owned generation buffers, staged K/V workspace, and bounded streamed read/decode buffers. Reservations are checked before the managed buffers are allocated, and charges remain live until those owned buffers are dropped.

The ledger does not claim complete process-memory coverage. Allocator metadata and fragmentation, Rust runtime/container overhead not included in a named charge, native/dependency allocations, file-system page cache, tokenizer/output growth, and legacy APIs that return newly owned `Vec` values (including the raw-cache `get_tensor`/`remove_budgeted` and persistent-weight `get_embedding`/`to_f32_vec` compatibility paths) remain outside or only coarsely represented. A standalone `StreamingLlamaModel` receives a borrowed budget, so callers must invoke its terminal `release_persistent` method before dropping it; the owning `InferenceEngine` performs that ordering automatically. Standalone core compute/reference helpers and calibration/profiling containers are likewise not automatically tied to the inference ledger. RSS and OS limits are reported separately where available; they are not enforced by `MemoryBudget`.

## Phase 2 ForgeCore backend

RAMforge now also exposes an explicit CPU-only ForgeCore path:

```text
ramforge run MODEL.gguf --ram 8G --prompt "Hello" --backend forgecore
    → forge_core::Model
    → forge_core::Context
    → forge_core::Batch
    → Context::decode()
    → forge_core::Logits
    → RAMforge tokenizer/sampling/output
```

Use `ramforge run ... --backend forgecore` to select it. The default
`--backend legacy` path remains available as the comparison/reference
`InferenceEngine`; ForgeCore failures never fall back to it implicitly. The
adapter is pinned to forgeCORE commit
`2be18b38a3416c02d064f03235defc17a16af0b1` through a Git dependency in the
workspace manifest (no sibling checkout, no local `[patch]` override) and keeps
direct `forge-sys` and llama.cpp/ggml FFI out of RAMforge. That forgeCORE
revision exposes `ModelOptions::use_extra_bufts`, generic host-resident tensor placement patterns (`ModelOptions::host_resident_tensor_patterns`), native MoE cache options (`ContextOptions::moe_cache_size`/`moe_cache_cpu_share`), atomic populated GPU paged-KV fork, mutation-integrity/mirror-coherence guards, atomic model-level expert group operations, transactional copy/COW destination-byte semantics, and the additive transfer cancellation/abandonment, owner-thread retirement and session-retirement contracts (`GPU_CANCELLATION_CONTRACT_VERSION=1`, `GPU_OWNER_RETIREMENT_CONTRACT_VERSION=1`, `GPU_SESSION_RETIREMENT_CONTRACT_VERSION=1`), which RAMforge consumes along with the documented residency, observation, expert-boundary and callback-scoped CUDA dynamic-expert APIs. The exact consumed
interface and upgrade procedure are documented in
[docs/FORGECORE_INTEGRATION.md](docs/FORGECORE_INTEGRATION.md).

Phase 2 does not claim GPU, ForgeCore-native per-allocation accounting, or
migration of the legacy numerical modules. RAMforge GGUF inspection, planning,
diagnostics, cache, residency, and accounting infrastructure remains retained;
ForgeCore native model, context, KV, and backend allocations remain outside
RAMforge's `MemoryBudget`, while safe device facts are reported only where the
adapter can observe them. The separate `--enforce-ram` supervisor described
below provides an operating-system hard cap; it is not a claim that
`MemoryBudget` controls native allocations. Runtime linking follows ForgeCore's
native runbook; arrange `LD_LIBRARY_PATH=$FORGE_LLAMA_DIR/build/bin` (or an
equivalent final-binary rpath) for the CPU shared libraries.

## Enforced host-memory budgets (cgroup v2)

`--ram` by itself remains a RAMforge-managed/planning value. Add
`--enforce-ram` to turn the same byte value into a hard kernel cap for the
supervised process group:

```sh
ramforge run MODEL.gguf --ram 512M --enforce-ram --ctx 256 --no-repack \
  --prompt "The capital of France is" --max-tokens 8 --temperature 0 \
  --backend forgecore --memory-report --profile
```

The supervisor creates an unprivileged child cgroup v2 below the caller's
delegated user subtree, writes `memory.max=<bytes>` and `memory.swap.max=0`,
sets `memory.oom.group=1`, re-execs the same command, and reports
`memory.peak`, `memory.events`, selected `memory.stat` counters, wall time, and
the child exit status. The cap applies to **charged memory of that process
group**: anonymous allocations, file-backed mapped pages charged to the group,
and kernel memory. It does not cap memory outside the group, and it does not
make RSS equal to the limit.

Weight residency: llama.cpp maps the GGUF file (`load_mode=mmap`) and currently
prefaults it with `MAP_POPULATE`. RAMforge does not copy the weights into its
own buffers, and it does not implement per-layer eviction on the forgeCORE
path. Under the cgroup cap, the kernel evicts clean file-backed weight pages and
refaults them on demand. `--no-repack` disables upstream CPU weight-repacking
buffers, which otherwise create a large anonymous copy of quantized weights.
For Qwen2.5-1.5B Q4_0 this reduced anonymous residency from 858.60 MiB to
155.74 MiB.

Cold-cache priming: when enforcement is active, RAMforge calls
`posix_fadvise(POSIX_FADV_DONTNEED)` for the model shards before load. This
makes the measured run pay for the pages it faults and makes the cgroup
accounting meaningful. It is a hint, not a guarantee; it cannot drop pages
that are still mapped or files on tmpfs. Keep large test models on disk-backed
storage.

Flags:

- `--enforce-ram`: hard cgroup v2 limit for the run.
- `--enforce-timeout SECONDS`: wall-clock cap (default 900). On timeout the
  supervisor writes `cgroup.kill`, reaps the child, and exits 124.
- `--ctx TOKENS`: ForgeCore context override. The legacy executor rejects it.
  Context size controls the KV cache and is essential for small budgets.
- `--no-repack`: disable llama.cpp CPU weight repacking.
- `--no-prefetch`: select `ModelLoadMode::MmapNoPrefetch`, which skips the
  native whole-file `MAP_POPULATE`. This requires the documented forgeCORE
  native patch; default `--backend forgecore` behavior remains prefaulted
  mmap.
- `--release-mapping-pages`: ask the native model to release resident pages
  from exactly its own file-backed mappings after load. On Linux this uses
  `madvise(MADV_DONTNEED)`; it does not unmap memory or invalidate tensor
  pointers. Unsupported platforms fail explicitly. This is independent of
  `--no-prefetch` and is a no-op when the mapping is already nonresident.
- `--inspect-layer N`: print exact native mapping metadata for tensors named
  `blk.N.*`. Shows file-backed versus anonymous tensors, mapping index, offset,
  size, and page bounds. It does not release pages.
- `--release-layer N`: request page release for the file-backed tensors in
  layer `N` after load. Pages shared with unselected file-backed tensors are
  skipped conservatively. This is tensor/range-scoped, not per-layer execution
  scheduling, and cannot guarantee a lower load-time peak. It conflicts with
  `--release-mapping-pages` and `--inspect-layer`.
- `--residency-policy off|observe|conservative|memory-bound|reuse-aware|active`:
  execution-aware residency policy. `off` is the default. `observe` builds
  inventory/plans and reports without mutation. `conservative` releases only
  tensors with no shared page bytes. `memory-bound` targets the configured
  soft budget. `reuse-aware` uses a valid in-memory graph profile to order cold
  resources first. `active` is the compatibility alias for memory-bound
  behavior. All mutation happens at a safe post-operation boundary; none occurs
  during decode.
- `--residency-target SIZE`: soft process residency target. Defaults to
  `--ram` for mutating policies. This is not a hard limit.
- `--residency-reserve SIZE`: safety reserve subtracted from the soft target.
- `--residency-report`: print the structured ledger, reconciliation, admission,
  plans, staging/application results, timing, and before/after observations.
- `--residency-report-json PATH`: write the same operation as a versioned JSON
  document (`schema_version: 1`). A write failure is a command error.
- `--residency-profile-load PATH`: load a validated execution profile for
  reuse-aware planning and staging order. Model identity, model size/mtime,
  inventory generation, schema, and native contract must match.
- `--residency-profile-save PATH`: atomically save the current complete trace
  profile (requires `--graph-trace`). Incomplete captures are rejected.
- `ramforge profile PATH [--model MODEL] [--json]`: inspect a persisted profile
  and, when `--model` is supplied, validate model identity.
- `--prediction`: enable deterministic predictive staging from
  `--residency-profile-load`. It conflicts with `--residency-prefetch`.
- `--prediction-min-confidence PERCENT`: minimum confidence (0–100).
- `--prediction-window SIZE`: strict predicted page-byte staging window.
- `--prediction-speculative SIZE`: portion of the window for medium-confidence
  speculative hints.
- `--prediction-max-inflight N`: configured concurrency bound; the current
  implementation executes one synchronous native prefetch call.
- `--prediction-history-load PATH`: validated feedback history.
- `--prediction-history-save PATH`: atomically save feedback after a complete
  trace (requires `--graph-trace`).
- `--residency-observe`: bounded Linux `mincore()` per-resource page residency
  observation. It is non-invasive and disabled by default.
- `--residency-observe-pages N`: page inspection limit (default 4096). Pages
  above the limit are reported unknown, never nonresident.
- `--residency-prefetch SIZE`: best-effort bounded tensor-page prefetch
  (`MADV_WILLNEED` hint). The plan deduplicates overlapping page ranges;
  requested, native-accepted, and observed mapping changes are reported
  separately.
- `--graph-trace`: opt-in bounded scheduler eval trace. It forces observed node
  groups to be computed separately and synchronized; expect overhead.
- `--graph-trace-events N`: retained event bound (default 4096).
- `--graph-trace-detail`: print individual trace events.
- `--node-dispatch-observe`: opt-in CPU node-dispatch observer. It emits one
  event per non-empty, compute-enabled node before workers enter that node's
  kernel. It is dispatch-start evidence, not a tensor read, page-fault, I/O,
  completion, or release-safety proof.
- `--node-dispatch-events N`: retained event bound (default 4096); overflow
  drops oldest events and reports `dropped_events`.
- `--node-dispatch-sample-pages N`: sample up to N file-backed pages per
  merged dispatch range; 0 disables sampling.
- `--node-dispatch-sample-budget N`: maximum fresh unique pages sampled per
  execution; resets at each decode. Reused cache observations do not consume it.
- `--node-dispatch-sample-strategy systematic|targeted|adaptive`: deterministic
  sampling policy. Systematic ignores cache; targeted skips fresh cached ranges
  and samples the rest; adaptive reuses fresh complete cache entries and samples
  stale ranges.
- `--node-dispatch-cache-capacity N`: bounded adaptive range-cache capacity.
- `--node-dispatch-cache-ttl N`: freshness window in event sequences.
- `--node-dispatch-force-fresh`: force systematic/no-cache behavior.
- `--node-dispatch-detail`: print individual dispatch events.

`ramforge benchmark` runs repeated real generation and reports measured
generation/decode tokens per second, TTFT, prompt throughput, native effective
configuration, and memory observations. `ramforge optimize` compares bounded
profile workloads and returns an advisory recommendation without switching a
live session. `ramforge serve` exposes the transport-independent inference
service over local JSON-lines stdin/stdout. `ramforge storage` assesses
destinations and performs only explicit, verified copies. See
[RUNTIME_OPERATIONS.md](docs/handoff/RUNTIME_OPERATIONS.md). Large-model
native limits and feasibility are documented in
[LARGE_MODEL_EXECUTION.md](docs/handoff/LARGE_MODEL_EXECUTION.md).

`ramforge calibrate` records bounded lifecycle memory snapshots (baseline,
model inspected/loaded, context created, prompt processed, decode steady,
context destroyed, model unloaded, final), model mapping residency, system/
cgroup facts, predicted requirements, estimate comparisons, and attribution.
`ramforge machine --calibration FILE` evaluates per-plan compatibility and
applies evidence only for exact matches. Candidate runtime flags
`--no-repack`, `--no-prefetch`, `--ubatch`, and `--sequences` make the
comparison explicit; unknown or mismatched dimensions remain incompatible or
insufficient and are not silently applied. See
[RUNTIME_CALIBRATION.md](docs/handoff/RUNTIME_CALIBRATION.md).

The node-dispatch JSON report also contains `scheduler_observation`, a
versioned observation-only contract with explicit provenance, global and
per-source page accounting, freshness/budget data, and invariant validation.
See [SCHEDULER_CONTRACT.md](docs/handoff/SCHEDULER_CONTRACT.md). The contract
cannot authorize eviction or release.

### Enforced budget matrix

Prompt `The capital of France is`, 1 greedy token, `--ctx 256`,
`--no-repack`, `--backend forgecore`, `--enforce-ram`, cold-cache primed.
Exact bytes: `8G` = 8,589,934,592; `4G` = 4,294,967,296; `1G` =
1,073,741,824; `100M` = 104,857,600.

| Model | Budget | Exact bytes | Exit | Peak charged | `max` events | OOM kills | Model mapping resident | Output |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Qwen2.5-1.5B Q4_0 | 8G | 8,589,934,592 | 0 | 1,243,525,120 | 0 | 0 | 1,011.16 MiB (100%) | ` Paris` |
| Qwen2.5-1.5B Q4_0 | 4G | 4,294,967,296 | 0 | 1,244,364,800 | 0 | 0 | 1,011.16 MiB (100%) | ` Paris` |
| Qwen2.5-1.5B Q4_0 | 1G | 1,073,741,824 | 0 | 1,073,741,824 | 1,457 | 0 | 857.93 MiB (84.8%) | ` Paris` |
| Qwen2.5-1.5B Q4_0 | 100M | 104,857,600 | 137 | 104,857,600 | 7,814 | 2 | n/a (OOM) | none |
| Pythia-70M Q8_0 | 8G | 8,589,934,592 | 0 | 137,224,192 | 0 | 0 | 71.48 MiB (100%) | ` the` |
| Pythia-70M Q8_0 | 4G | 4,294,967,296 | 0 | 137,224,192 | 0 | 0 | 71.48 MiB (100%) | ` the` |
| Pythia-70M Q8_0 | 1G | 1,073,741,824 | 0 | 137,224,192 | 0 | 0 | 71.48 MiB (100%) | ` the` |
| Pythia-70M Q8_0 | 100M | 104,857,600 | 0 | 104,857,600 | 373 | 0 | 33.24 MiB (46.5%) | ` the` |
| GPT-NeoX-20B Q4_K_M (prefetch) | 8G | 8,589,934,592 | 0 | 8,589,934,592 | 54,721 | 0 | 7.65 GiB (62.5%) | ` Paris` |
| GPT-NeoX-20B Q4_K_M (`--no-prefetch`) | 8G | 8,589,934,592 | 0 | 8,589,934,592 | 7,979 | 0 | 7.64 GiB (62.4%) | ` Paris` |

"Model mapping resident" is a point-in-time `/proc/self/smaps` sample taken
after decode, not a peak. "Peak charged" is the cgroup's `memory.peak`.

The Qwen 100M case is a controlled failure: its minimum anonymous working set
(155.74 MiB plus kernel overhead) is larger than 100 MiB, so the kernel OOM-kills
the process group. The supervisor reports exit 137, `oom_kill=2`, and
`Result: cgroup OOM kill`; it does not report success. Pythia-70M at 100M is
different: its smaller anonymous working set fits, and the kernel reclaims
about half of its 71.48 MiB weight mapping while the run still completes.

### Measured cost of bounded residency

Qwen2.5-1.5B Q4_0, same prompt, 8 greedy tokens, `--ctx 256`, cold-cache primed.
The unbounded row is a separate warm/no-cgroup reference run; the enforced rows
are the meaningful comparison. Warm and cold no-enforce runs were nearly
identical on this SSD (TTFT 230 ms, 11.8 tok/s), so the slowdown below is
dominated by cgroup reclaim, not cache temperature.

| Configuration | Budget | Peak charged | Model resident | TTFT | Decode | Wall | Max RSS |
|---|---:|---:|---|---:|---:|---:|---:|
| Unbounded, `--no-repack` | 1G requested (diagnostic) | n/a | 1,011.16 MiB (100%) | 230 ms | 11.84 tok/s | 1.50 s | 1.16 GiB |
| Enforced, repack enabled | 1G | 1 GiB | 147.67 MiB (14.6%) | 430.9 ms | 3.43 tok/s | 3.86 s | 1.005 GiB |
| Enforced, `--no-repack`, prefetch | 1G | 1 GiB | 845.59 MiB (83.6%) | 345.1 ms | 3.63 tok/s | 3.07 s | 1.006 GiB |
| Enforced, `--no-repack`, `--no-prefetch` | 1G | 1 GiB | 843.42 MiB (83.4%) | 709.3 ms | 3.29 tok/s | 3.32 s | 1.01 GiB |
| Enforced, `--no-repack` | 512M | 512 MiB | 334.74 MiB (33.1%) | 656 ms | 1.59 tok/s | 5.87 s | 530 MB |
| Enforced, `--no-repack` | 256M | 256 MiB | 84.36 MiB (8.3%) | 790 ms | 1.53 tok/s | 6.17 s | 270 MB |

Disabling repacking at 1G reduced TTFT from 430.9 ms to 345.1 ms and wall time
from 3.86 s to 3.07 s while cutting anonymous residency by about 5.5x. The
512M and 256M runs keep only 33.1% and 8.3% of the weight mapping resident and
pay for refaults; they are correctness and fit demonstrations, not throughput
targets. All successful Qwen rows produced the same text.

`/usr/bin/time -v` file-system input counts show the refault amplification:
5,211,776 512-byte blocks at 1G (about 2.7 GB), 17,160,536 at 512M (about
8.8 GB), and 18,262,968 at 256M (about 9.4 GB), against a 1.07 GB model file.
The 20B prefetch run reported 50,728,408 blocks (about 26 GB) for a 13.1 GB
file. These are kernel block counters, not model bytes, and confirm that the
bounded runs trade I/O for resident memory.

The `--no-prefetch` mode removes the initial whole-file fault:
Qwen2.5-1.5B at 1G loaded in 342.3 ms instead of 706.7 ms, with process RSS
after load of 80.35 MiB instead of 1,017.01 MiB. TTFT rose from 348 ms to
709 ms because prompt processing then faulted the weights on demand; decode was
3.29 tok/s instead of 3.71 tok/s and wall was 3.32 s instead of 3.07 s. The
cgroup peak stayed exactly 1 GiB, the output was identical, and major faults
rose from 552 to 834. This is controlled demand paging, not per-layer
residency.

For GPT-NeoX-20B at 8G, prefetch took 16.94 s wall, 6.64 s setup, and
50,728,408 input blocks; `--no-prefetch` took 7.72 s wall, 0.126 s setup, and
25,383,576 input blocks. Load-time RSS fell from 7.95 GiB to 35.36 MiB, and
cgroup `max` events fell from 54,721 to 7,979. TTFT was 7.385 s, mapping
residency after decode was 7.64 GiB (62.4%), cgroup peak was exactly 8 GiB,
and the output was the same ` Paris`.

### Model-scoped page release

`--release-mapping-pages` calls the new native
`llama_model_release_pages()` after load, before context creation. The native
operation walks only `model->pimpl->mappings`, releases their mapped fragments
with Linux `madvise(MADV_DONTNEED)`, never unmaps, and returns `ENOTSUP` on
unsupported platforms. It is not pathname matching and cannot touch another
model's mappings.

Qwen2.5-1.5B, 1G, `--no-repack`, 8 greedy tokens:

| Mode | Mapping before | Mapping after | TTFT | Decode | Wall | Peak cgroup | Input blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefetch + release | 936.70 MiB | 0 B | 498.0 ms | 3.52 tok/s | 3.36 s | 1 GiB | 6,158,504 |
| no-prefetch + release | 0 B | 0 B | 668.2 ms | 3.31 tok/s | 3.22 s | 1 GiB | 4,795,560 |

Both produced the same text. Release after a prefetch load removes the
resident mapping before decode, but the later prompt refaults the weights; it
is not a throughput optimization by itself.

Small fixture, Pythia-70M, 192M enforced: mapping `71.48 MiB -> 0 B`, cgroup
peak `137,744,384 B`, output ` the`, exit 0.

GPT-NeoX-20B, 8G, 300 s timeout, `--no-repack --release-mapping-pages`
(default prefetch): mapping `7.93 GiB -> 0 B`; TTFT 6.823 s; wall 12.58 s;
model mapping resident after decode 7.64 GiB (62.5%); cgroup peak exactly
8 GiB; 51,732 `max` events; 44,184,776 input blocks; no OOM; output ` Paris`.
The native test loads two tiny models and reports `A 8192->0, B 8192->8192`,
then decodes successfully against A, confirming model scoping and pointer
validity.

### Layer-scoped mapping release

`--inspect-layer N` and `--release-layer N` use native tensor metadata, not
pathname matching. RAMforge groups tensors by the tested models' `blk.N.*`
naming; this is layer policy, not a native layer index. If no tensors match,
the request fails explicitly.

Qwen2.5-1.5B layer 0:

- `--no-repack`: 12 tensors, 12 file-backed, 0 anonymous.
- Repacking enabled: 12 tensors, 5 file-backed, 7 anonymous. Anonymous
  repacked tensors are reported, not misclassified.
- `--release-layer 0` at 1G: released 25.12 MiB, skipped 8.00 KiB shared;
  mapping residency `936.84 -> 911.72 MiB`; TTFT 351.6 ms; decode 3.55 tok/s;
  wall 3.16 s; cgroup peak 1 GiB; output unchanged. No-release at the same
  settings was TTFT 345.1 ms, 3.63 tok/s, 3.07 s, so layer release was close
  to neutral here.

Pythia-70M layer 0 at 192M: released 3.21 MiB, skipped 8.00 KiB; mapping
`71.48 -> 68.27 MiB`; wall 0.209 s; output ` the`; exit 0.

GPT-NeoX-20B layer 0 at 8G/300 s: 12 tensors, all file-backed; 293.93 MiB
submitted to release, 0 shared pages skipped; mapping residency was
`7.92 GiB -> 7.92 GiB`, so **no measurable RSS drop** was observed because
those pages were already nonresident under the 8G cap. TTFT 9.207 s; wall
15.18 s; cgroup peak exactly 8 GiB; 56,479 `max` events; output ` Paris`.
`released_bytes` reports page bytes submitted, not proof of an RSS drop.

This is range-scoped page advice, not execution scheduling. It does not
release pages during decode, does not implement per-layer eviction, and does
not guarantee a lower load-time peak.

### Execution-aware residency engine

The runtime now has a RAMforge-owned residency engine
(`ramforge-runtime/src/residency_engine.rs`) connected to the real forgeCORE
decode path:

1. Build a model-scoped `ResourceInventory` from native tensor metadata.
2. Classify file-backed, anonymous/repacked, and unknown resources.
3. Infer layer identity only from the tested `blk.N.*` naming convention; an
   unrecognized name remains unknown.
4. Compute page ranges and conservative shared-page bytes.
5. Apply a deterministic policy with soft target, safety reserve,
   required/pinned exclusions, and estimated reclaimable capacity.
6. Enforce lifecycle transitions around decode:
   `ModelReady -> PreparingOperation -> Executing -> Synchronizing -> SafeBoundary -> Planning -> Applying -> SafeBoundary`.
7. Apply releases only after the context is dropped at a safe boundary.
8. Report estimates, native results, and before/after observations separately.

`decode_tokens` copies logits through `llama_get_logits_ith`, which synchronizes
native work; the adapter also calls `synchronize()` explicitly before the
lifecycle enters `SafeBoundary`. No release is attempted while a decode is
active. There is no intra-decode layer callback or layer eviction scheduler.

Qwen2.5-1.5B Q4_0, 1 GiB enforced, `--no-repack`, prompt
`The capital of France is`, 8 greedy tokens, `--ctx 256`:

| Policy | TTFT | Decode | Wall | Mapping before/after | Process RSS before/after | Peak cgroup |
|---|---:|---:|---:|---|---|---:|
| off | 360.3 ms | 3.46 tok/s | 3.21 s | 856.64 MiB / 856.64 MiB | 1.00 GiB / 1.00 GiB | 1 GiB |
| observe, target 512M | 364.0 ms | 3.20 tok/s | 3.41 s | 862.54 / 862.54 MiB | 1.00 / 1.00 GiB | 1 GiB |
| active, target 512M | 353.1 ms | 3.41 tok/s | 3.31 s | 855.68 / 476.57 MiB | 1021.21 / 642.10 MiB | 1 GiB |

Active post-operation result: 30 selected tensors, 514.44 MiB submitted,
84.00 KiB shared pages skipped; mapping delta `-397,520,896` bytes; process RSS
delta `-397,525,760` bytes; cgroup current unchanged at 1022.50 MiB; peak
1 GiB; no OOM. The plan's `estimated_after` was 506.84 MiB and
`estimated_budget_met=true`, but the observed process RSS remained 642.10 MiB
above the 512 MiB target. The estimate is not a guarantee: anon/KV/scratch
memory and unsubmitted/shared pages remain. The cgroup remains the enforcement
mechanism; the soft target is policy only.

Observe mode selected 31 tensors in its post-operation plan and performed no
native release; mapping and process residency were unchanged. Admission for
both target-512M runs was `AdmittedWithWarning`, because current process
memory plus reserve exceeded the soft target.

### Graph trace, manifest, and bounded staging

`--graph-trace` installs the pinned public scheduler eval callback. For each
observed node group, the scheduler computes the group and calls
`ggml_backend_synchronize` before the `ask == false` callback. forgeCORE
records node name, op name, source names/transient IDs, size, phase, and an
explicit `BackendSynchronized` completion. Tracing disabled uses the original
scheduler path.

Qwen2.5-1.5B Q4_0, 1 GiB, one token, `--graph-trace-events 4096`:

- 958 requested and 958 synchronized-completion events; 1,916 retained; 0 dropped.
- Manifest: 958 nodes, 1,050 tensor resources, `edges_known=true`,
  `completion_proven=true`.
- Last-use analysis: 1,050 graph-order relationships, 0 unknown.
- `intra_decode_safe=false`: graph-order last use does **not** prove the next
  graph/token will not reuse the weight.
- Wall 1.108 s; cgroup peak 1 GiB; output ` Paris`.

With `--graph-trace-events 512`, 1,404 events were dropped and only 512
retained; the manifest covered 256 nodes/292 resources. Bounded tracing is
explicitly incomplete at overflow.

`--residency-prefetch 128M --no-prefetch` on Qwen:

- Staging plan selected 95 file-backed tensors, 128.00 MiB;
  884.48 MiB skipped by the staging limit.
- Native `MADV_WILLNEED` accepted 127.72 MiB.
- Mapping RSS before/after: `0 -> 0`; no measurable residency change was
  observed. The request is a hint, not a synchronous read or a guarantee.

`ramforge support` reports residency capabilities: tensor metadata, release,
prefetch, trace, and between-operation residency are supported; graph
dependency/last-use proof is partial; intra-decode residency and GPU are
unsupported. It also lists the policy profiles, the ledger/reconciliation
surface, JSON report schema, the native lifetime contract, and the fact that
execution profiles are bounded diagnostic inputs. Profiles may be persisted
with explicit validation, but they are never execution guarantees.

### Unified ledger, profiles, and policy profiles

The runtime now has a model-scoped memory ledger
(`ramforge-runtime/src/memory_ledger.rs`) with explicit categories and
provenance. It keeps file-backed logical bytes, anonymous weights, mapping
resident bytes, mapping PSS, process RSS/peak, cgroup current/peak, staging
requested/accepted bytes, and unknown KV/scratch/runtime components distinct.
Unknown components remain `None` with a reason; they are not silently added as
zero. Reconciliation reports `RSS - mapping resident` and
`cgroup current - RSS` as signed differences, not as a single “overhead”
number. See [MEMORY_ACCOUNTING.md](docs/handoff/MEMORY_ACCOUNTING.md).

Graph manifests now feed an execution profile
(`ramforge-runtime/src/execution_profile.rs`). A capture containing multiple
graph executions is split by execution id before analysis, so transient native
node ids are never merged across graphs. Profiles store stable tensor names,
graph-order access ranges, observation counts, completeness, and invalidation
state. Incomplete, cyclic, or ambiguous captures are rejected as profile
evidence. Profiles are validated against model identity and inventory
generation before `reuse-aware` planning.

Profiles can now be persisted with `--residency-profile-save` and loaded with
`--residency-profile-load`. The file is versioned, bounded to 16 MiB and
100,000 tensor entries, written atomically, and contains only stable tensor
names/order. It does not contain transient native node IDs. Validation checks
schema, profile version, model path, model size/mtime, inventory generation,
native contract version, completeness, and invalidation. `ramforge profile`
inspects the file; adding `--model` validates model identity. A loaded profile
is used for staging order and post-operation reuse-aware planning, but it is
not proof that the next prompt will access the same tensors. See
[GRAPH_SAFETY.md](docs/handoff/GRAPH_SAFETY.md).

### Native execution-quiescence contract

ForgeCore now exposes the native contract added by the tracked patch:

- a model instance id and residency contract version;
- model active/in-flight context counts and a point-in-time quiescent flag;
- context id, execution generation, in-flight/synchronized state;
- `ResidencyError::{Busy, Unsupported, Invalid, Native}`.

A context holds a native shared lease from asynchronous graph submission until
`llama_synchronize` (or destruction) observes completion. Page release takes
the exclusive side with a non-blocking attempt and returns `EBUSY` if any
context is in flight. RAMforge binds the manager to the model instance,
observes quiescence after session drop, and marks resources
`ReleaseEligible` only at that operation boundary. Graph-node completion alone
cannot reach `ReleaseEligible`; `FinalUseProven` remains unreachable for model
weights. The tests exercise two simultaneous contexts, stale/mismatched
contracts, release rejection, context-drop synchronization, and inference
after page release.

This is a safe **between-operation physical page** contract. It is not
intra-decode eviction: a synchronized context still owns model weights for
future tokens. Context-owned KV/scratch buffers have no independent native
release API and remain unsupported.

SmolLM2-135M Q4_K_M, 272 file-backed tensors, context 256, 4 greedy tokens,
target 128 MiB, no cgroup enforcement, median of two runs unless noted:

| Policy | Selected | Mapping RSS delta | Process RSS before/after | Cgroup current delta | TTFT |
|---|---:|---:|---|---:|---:|
| off | 0 | 0 B | 164.30 / 164.30 MiB | ~0 B | 28.2 ms |
| observe | 12–13 | 0 B | 164.25 / 164.25 MiB | ~0 B | 28.4 ms |
| conservative | 0 | 0 B | 164.21 / 164.21 MiB | ~0 B | 25.5 ms |
| memory-bound | 12–13 | -38,387,712 B | 164.23 / 127.63 MiB | ~0 B | 27.0 ms |
| active | 13 | -38,748,160 B | 164.30 / 127.37 MiB | ~0 B | 27.5 ms |
| reuse-aware (valid profile) | 134 | -46,923,776 B | 172.23 / 127.48 MiB | ~0 B | 26.7 ms |

The reuse-aware result required a complete 16,384-event profile; with the
default 4,096-event cap a four-token capture was truncated, the profile was
rejected as incomplete, and the plan reported `profile_used=false`. That is
intentional. `conservative` selected nothing because this model’s aligned
tensor ranges all share pages; the policy refuses to claim those pages as
uniquely reclaimable. The native release call still protected shared pages in
the other mutating policies. A 64 MiB bounded staging plan selected 227 tensors
and requested 63.98 MiB of deduplicated page ranges; the native accepted
63.98 MiB and mapping RSS stayed at 98.87 MiB, an honest zero-change hint.

The report now includes prompt tokens, generated tokens, TTFT, decode/total
wall time, stop reason, and an output token fingerprint. It also separates
end-to-end time from inference latency: end-to-end includes model/profile/
history loading, prediction, planning, staging, inference, and explicit
synchronization; TTFT is not used as a proxy for total cost. It remains diagnostic:
the soft target is not a hard limit, release submission is not physical
reclamation, and cgroup usage can stay flat while mapping/process RSS falls.
Persisted profile example:

```sh
ramforge run model.gguf --backend forgecore --ram 192M --ctx 256 \
  --graph-trace --graph-trace-events 16384 --residency-policy reuse-aware \
  --residency-target 128M --residency-profile-save profile.json \
  --prompt "The capital of France is" --max-tokens 1

ramforge profile profile.json --model model.gguf --json
```

A reproducible harness is documented in
[BENCHMARKS.md](docs/handoff/BENCHMARKS.md).

### Residency observation and end-to-end cost

`PageResidencySnapshot` uses Linux `mincore()` on bounded tensor page ranges
located through `/proc/self/maps`. It does not fault pages in, evict pages, or
expose addresses. Mappings that cannot be found, unsupported platforms, and
pages above the inspection limit are `unknown`, never zero.

Human and JSON reports include resident/nonresident/unknown pages, sampled
status, inspection elapsed time, and before/after-staging snapshots. Prediction
is static, so it runs before the initial observation; selected prefetch
resources are then sampled first and the remaining page budget covers general
mappings. Overlapping tensor ranges in one native mapping consume the budget
once. Selected, general, partial, and unknown populations are reported
separately; a partially observed tensor is never called fully resident.
Prefetch correlation distinguishes:

- already resident before prefetch;
- became resident after prefetch;
- remained nonresident;
- unknown;
- access observed/not observed/unknown;
- clearly useful, potentially useful, redundant, ineffective, wasted,
  evicted-before-use, or benefit unknown.

"Clearly useful" is not assigned without a measured physical/performance
benefit. Before-access residency is not observed, so eviction before use and
avoided-load causality remain unknown. Targeted sampling uses the same bounded
observation and remains diagnostic-only; it is off by default and must not be
enabled for normal throughput measurements. Full observation previously cost
about **54 ms per snapshot**, or **158 ms** for three. Interval population
accounting keeps a 64-page targeted sample at about **1–2 ms per snapshot** in
the final matrix; observation overhead no longer dominates that sample.

The five-arm benchmark supports separate warm and controlled-nonresident runs
via `--cache-condition warm|isolated-nonresident`. The controlled mode copies
the model, applies `fsync` + `POSIX_FADV_DONTNEED` only to that copy, and
verifies every probed page with `mincore`; preparation failure never becomes a
cold claim. The five-arm benchmark reports both inference latency and end-to-end
latency. In the 256 MiB cgroup matrix, predictive TTFT was lower on several
workloads, but end-to-end latency was not: short-short was 285.1 ms baseline
vs 295.0 ms predictive; short-long 447.9 vs 469.5 ms; long-short 911.2 vs
921.1 ms. The staging/prediction overhead and variance outweighed the TTFT
association. No predictive speedup is claimed.

## Predictive staging

`prediction.rs`, `prediction_planner.rs`, and `prediction_sim.rs` implement a
deterministic predictor/planner/coordinator. It consumes a validated execution
profile and optional feedback history, matches only stable tensor names, and
ranks predicted accesses by confidence and observed graph order.

High-confidence predictions may be staged within `--prediction-window`;
medium-confidence predictions may use only `--prediction-speculative`.
Unknown-size, anonymous, admission-rejected, and below-threshold resources are
rejected or deferred with explicit reasons. Page ranges are deduplicated before
the native prefetch call. Requested bytes, native-accepted bytes, and observed
mapping changes remain separate.

Prediction never authorizes release. The report's `prediction.plan.release_authorized`
is always false; release still uses the manager plan plus the native lifetime
gate at a post-operation boundary. `FinalUseProven` remains unreachable for
model weights.

```sh
ramforge run model.gguf --backend forgecore --ram 192M --ctx 256 \
  --no-repack --graph-trace --graph-trace-events 16384 \
  --residency-policy observe --residency-target 128M \
  --residency-profile-load profile.json \
  --prediction --prediction-min-confidence 40 \
  --prediction-window 64M --prediction-speculative 16M \
  --prediction-history-save prediction-history.json \
  --residency-report
```

SmolLM2-135M Q4_K_M, 1 token, one loaded profile, 64 predictions:

- 64 medium-confidence predictions initially; 56 selected for speculative
  prefetch after confidence/budget filtering;
- requested **16,650,240 B**, native-accepted **16,650,240 B**;
- observed mapping RSS delta **0 B** — a successful hint with no observable
  residency change;
- feedback: 64 hits, 0 misses, 0 wasted staged bytes for that trace.

With a warm feedback history, the same profile produced 64 high-confidence
predictions, requested/accepted **17,375,232 B**, and still **0 B** observed
mapping delta. A five-repetition, four-workload matrix found no mapping/RSS
reduction. Under a 256 MiB cgroup, predictive medians had fewer major faults
and lower TTFT on three workloads, but the long-workload result was
neutral/slightly worse. A one-repetition Qwen2.5-1.5B matrix was worse for
three of four workloads and slightly better for one; no general speedup is
claimed. Cache state was uncontrolled, so these are associations, not proven
causal improvements. See [BENCHMARKS.md](docs/handoff/BENCHMARKS.md).

The deterministic simulator:

```sh
ramforge simulate --budget 12K --window 8K --json
```

exposes 16 deterministic scenarios and five strategies. Results include
initial residency, prediction precision/recall, newly resident/redundant/
ineffective/wasted/deferred/rejected/evicted bytes, reread bytes, component
costs, end-to-end cost, and net benefit. Unknown initial residency or staging
effect marks benefit unknown; prediction precision is never treated as benefit.
`ramforge simulate --scenario all --json` emits the bounded versioned report.
See [PREDICTION.md](docs/handoff/PREDICTION.md).

### GPT-NeoX-20B under 8 GiB

The 20B GGUF is 13,135,032,320 B on disk and 13,133,230,080 tensor bytes,
SHA-256 `1a35c13535c26bb925a2379d9f021de67a0390124ffe2051aa94412002652d6d`. It
was executed with:

```sh
ramforge run models/gpt-neox-20b.i1-Q4_K_M/gpt-neox-20b.i1-Q4_K_M.gguf \
  --ram 8G --enforce-ram --enforce-timeout 300 --ctx 128 --no-repack \
  --no-prefetch --prompt "The capital of France is" --max-tokens 1 \
  --temperature 0 --backend forgecore --memory-report --profile
```

Remove `--no-prefetch` for the prefetch comparison.

With the default prefetch mapping: exit 0; actual context 256; 5 prompt
tokens; output ` Paris`; wall 16.94 s; model load plus tokenization 6.64 s;
TTFT 10.03 s; model mapping 12.23 GiB with 7.65 GiB resident (62.5%); cgroup
peak exactly 8 GiB; anonymous 319.08 MiB; file-backed 7.65 GiB; kernel
36.45 MiB; 54,721 `max` events; 190 major faults; cgroup swap peak 0; max RSS
7.97 GiB.

With `--no-prefetch`, the same model, prompt, context, budget, and timeout
completed in 7.72 s wall with 0.126 s setup and 7.385 s TTFT. Process RSS after
load was 35.36 MiB; mapping residency after decode was 7.64 GiB (62.4%);
cgroup peak was exactly 8 GiB; anonymous 329.79 MiB; file-backed 7.64 GiB;
7,979 `max` events; 159 major faults; cgroup swap peak 0; max RSS 7.97 GiB;
input blocks 25,383,576. Output was the same ` Paris`.

These are one greedy token from one run each. They are evidence that a model
larger than the cap can execute with bounded charged memory; they are not
throughput, quality, or bit-exact numerical parity evidence. During the tests
the host's overall swap usage moved within roughly 3.5-5.4 GiB (other processes
under page-cache pressure); the supervised cgroup reported zero swap and no
swap configuration was changed.

### Enforcement limits

- The cgroup caps charged memory, not all host page cache. Shared file pages
  charged to another cgroup are outside this cap; mapping RSS/PSS is reported
  separately.
- The default pinned loader prefaults the whole mapping at load. Large models
  therefore pay a long load and reclaim/refault cost even when peak residency
  is bounded. `--no-prefetch` avoids the initial whole-file fault and moves the
  cost to prompt/decode demand faults; it does not reduce total I/O when the
  model is fully exercised.
- There is no per-layer execution scheduler or staging queue on the forgeCORE
  path. `--release-layer` operates on exact tensor ranges and is called
  between operations, not during decode; layer grouping uses the tested
  `blk.N.*` naming convention. The kernel's demand paging remains the per-page
  mechanism.
- `--enforce-ram` requires cgroup v2 memory delegation. If unavailable, the
  command fails with an actionable error and does not silently fall back to
  diagnostic-only mode. cgroup v1 is unsupported.
- `memory.swap.max=0` is written when the swap controller exposes it, and
  `Peak swap` is reported. If that file is absent, `memory.max` still caps
  charged RAM but swap is not additionally excluded.
- The enforced timeout path is tested: Qwen2.5-1.5B at 512M with
  `--enforce-timeout 1` exits 124, reports `Result: timeout; cgroup killed`,
  and leaves no cgroup behind.
- The 20B model was measured only at 8G. It was not run at 4G, 1G, or 100M.
- Not run in this sprint: Qwen2.5-7B, DeepSeek-Coder-V2-Lite, and
  Qwen2.5-Coder-32B. DeepSeek-Coder-V2-Lite is a 10,364,416,768 B
  `deepseek2` model that inspects/plans but is not in the validated forgeCORE
  execution registry. The 32B model was not attempted without a measured plan.
- CUDA GPU execution is validated for the forgeCORE adapter; the legacy executor remains CPU-only.

## Architecture and quantization matrix

RAMforge tracks two execution backends separately. `inspect` and `plan` are
generic GGUF operations; a `yes` in one execution column is not a claim about
the other backend.

| Architecture | Aliases | Inspect | Plan | Legacy executor | forgeCORE/libllama | Real-model evidence |
|---|---|---:|---:|---|---|---|
| `llama` | — | yes | yes | yes | yes | SmolLM2-135M, Q4_K_M |
| `qwen2` | `qwen2.5` | yes | yes | yes | yes | Qwen2.5-1.5B, Q4_0 |
| `gptneox` | `gpt_neox` | yes | yes | **not-yet** | **yes** | Pythia-70M-deduped, Q8_0 |
| `mistral` | — | yes | yes | not-yet | not-yet | literal `mistral` tag is not a validated execution path; Mistral GGUFs normally declare `llama` |
| `qwen3` | — | yes | yes | not-yet | not-yet | not validated |
| `qwen35` | `qwen3.5`, `qwen3_5` | yes | yes | not-yet | not-yet | hybrid attention/SSM; intentionally not aliased to qwen2 |
| `gemma` | `gemma2`, `gemma3` | yes | yes | not-yet | not-yet | not validated |
| `phi` | `phi2`, `phi3`, `phi4` | yes | yes | not-yet | not-yet | not validated |

Quantization is also backend-specific:

| GGUF type | Legacy RAMforge executor | forgeCORE/libllama |
|---|---|---|
| `F32`, `F16`, `BF16` | yes | delegated to the pinned native runtime |
| `Q4_0`, `Q5_0`, `Q8_0` | yes | delegated; real end-to-end evidence for Q4_0 and Q8_0 |
| `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` | yes | delegated; real end-to-end evidence for Q4_K_M |
| `Q4_1`, `Q5_1`, `Q8_1`, `IQ*`, other types | no (explicit preflight error) | delegated to llama.cpp; RAMforge makes no enumeration claim |

The legacy column is backed by the compact `TensorData` variants and the
block-wise kernels in `ramforge-core/src/quant.rs`. The forgeCORE column is
deliberately not an enumeration: once a model reaches the forgeCORE backend,
llama.cpp owns tensor decoding. RAMforge only claims the type/architecture
combinations for which it has real execution evidence.

The registry is visible with:

```sh
ramforge support
ramforge inspect MODEL.gguf
ramforge plan MODEL.gguf --ram 1G
ramforge machine --model MODEL.gguf --ram 1G --json
ramforge calibrate MODEL.gguf --ram 1G --context 256 --threads 4 --json
ramforge benchmark MODEL.gguf --profile balanced --runs 3 --warmup 1
ramforge optimize MODEL.gguf --runs 2 --max-tokens 4
ramforge serve MODEL.gguf --profile balanced
ramforge storage MODEL.gguf --dest /mnt/fast-ssd
```

`inspect` and `plan` print separate `legacy-run` and `forgecore-run` states.
The legacy preflight for a GPT-NeoX model fails with an actionable message:

```text
architecture 'gptneox' is not supported by RAMforge's legacy executor, but it
is validated for execution through the forgeCORE/libllama backend:
inspection=true planning=true legacy-execution=not-yet forgecore-execution=yes
(...); re-run with `--backend forgecore`.
```

No weights are read on that path, and no backend switch is implicit.

### GPT-NeoX/Pythia evidence (2026-10-25)

Fixture: `mradermacher/pythia-70m-deduped-GGUF`,
`pythia-70m-deduped.Q8_0.gguf`, 76,722,400 B, SHA-256
`94788a58bb81431b7058837ec2371c303edb20384b615f0afabfa81539294e0d`,
GGUF v3, 6 layers, 512 embedding, 8 heads, 2048 FFN, 16 rotary dimensions,
parallel residual enabled.

With the fixture outside the repository:

```sh
ramforge run /path/to/pythia-70m.Q8_0.gguf --ram 1G \
  --prompt "The capital of France is" --max-tokens 8 \
  --temperature 0 --backend forgecore --memory-report
```

Result: exit 0, **5 prompt tokens** `[510, 5347, 273, 6181, 310]`, output
` the capital of the French Empire.`, 8 tokens, 0.14 s wall, max RSS
167,668 KiB, 1 GiB requested (this particular run did not use
`--enforce-ram`; see the enforced matrix above), logical GGUF tensor bytes
74,948,608 B, `Swaps: 0`. The native llama.cpp probe encodes the same prompt as
the same five ids and produces the same greedy prefix. A second greedy run
produces identical ids.

The tokenizer fix that made this possible: when
`tokenizer.ggml.add_bos_token` is absent, BPE/GPT-2 vocabularies now default to
**no BOS**, matching llama.cpp; SentencePiece vocabularies still default to
BOS. The previous unconditional `true` inserted token `0` into Pythia prompts.

Independent numerical check: a NumPy GPT-NeoX forward pass implemented from
the GGUF metadata and dequantized Q8_0 weights, with the same five prompt ids,
reproduces the native final-token logits:

- top-1 token id: **253** in both;
- top-10 overlap: **9/10**;
- cosine similarity: **1.000000046**;
- max absolute logit difference: **0.929** on logits of magnitude ~1,579
  (about 0.06% relative), consistent with ggml's f16 GELU lookup table and
  floating-point reduction order.

This is an independent architecture/graph check, not a claim of bit-exact
parity. It covers one 70M fixture; it is not broad model-quality validation.

The real 20B GPT-NeoX GGUF
(`models/gpt-neox-20b.i1-Q4_K_M/...`, 13,135,032,320 B, 13,133,230,080 tensor
bytes) is inspectable and plannable at 8G, 4G, 1G, and 100M. It was executed
under the 8 GiB cgroup cap described above: exit 0, 7.65 GiB of the 12.23 GiB
mapping resident at the end-of-run sample, 54,721 limit events, no OOM kill,
and one greedy token ` Paris` in 16.94 s. This supersedes the earlier inspect/plan-only status.
It is one controlled run, not a claim of acceptable throughput or quality; the
pinned loader still prefaults the whole file, and there is no per-layer staging
on the forgeCORE path. The 4G, 1G, and 100M 20B cases were not run.

## Phase 4 static device selection

Phase 4 adds a RAMforge-owned static execution boundary without changing the
legacy default. The safe ForgeCore device registry is exposed through
`DeviceRegistry::discover()`, with explicit `DeviceId`, `BackendId`,
`DeviceKind`, capability, selection, and `ExecutionConfig` types. The CLI
accepts:

```text
--backend forgecore --device cpu
--backend forgecore --device id:<device-id>
--backend forgecore --device backend:<backend-id>:<index>
```

CPU is selectable and remains first-class. Native GPU/accelerator facts and
safe free/total memory values are preserved when ForgeCore reports them.
The pinned ForgeCore revision exposes public static model-load/offload options,
but this RAMforge refresh intentionally does not enable non-CPU model
execution, scheduling, or placement policy. Non-CPU selections therefore fail
explicitly with no CPU fallback. Zero/unavailable VRAM and native allocation
values remain unknown; device selection is not residency proof. See
[`docs/handoff/PHASE_4_ENGINEERING_REPORT.md`](docs/handoff/PHASE_4_ENGINEERING_REPORT.md)
for the boundary and validation record.

## Capabilities

### Milestone 1 – GGUF Inspection
- Magic, header, metadata KV, tensor descriptors, file offsets, byte lengths

### Milestone 2 – Memory Budget & File-Backed Access
- `MemoryBudget`, `parse_memory_size()` (`8G`, `8GiB`, `8192M`, `512MiB`, etc.)
- `GgufDataSource` range reads
- `BoundedCache` LRU
- `ramforge plan` with runtime-aligned persistent/largest-layer memory preflight for executable architectures

### Milestone 3 – First Real CPU Inference
- Legacy architectures `llama`, `qwen2`; the explicit forgeCORE/libllama backend additionally executes validated `gptneox` (GPT-NeoX/Pythia)
- F32/F16/BF16, tokenizer, RMSNorm, RoPE, attention, SwiGLU, KV cache, sampling
- `ramforge run`

### Milestone 4 – Out-of-Core Layer Streaming
- Only persistent weights resident initially; layers loaded on demand → compute → release
- `ResidencyStats` proves total > budget while peak resident < total and peak managed ≤ budget

### Milestone 5 – Native Quantized Tensor Support

**Supported formats:**
- `Q4_0`: block 32, 18 bytes (2B half scale `d` + 16B packed 4-bit quants, dequant `d*(q-8)`)
- `Q5_0`: block 32, 22 bytes (2B half scale `d`, 4B fifth-bit mask, 16B packed 4-bit quants; dequant `d*(q-16)`)
- `Q8_0`: block 32, 34 bytes (2B half scale `d` + 32B int8 quants, dequant `d*q`)
- `Q4_K`: block 256, 144 bytes (2B half `d`, 2B half `dmin`, 12B scales (8 scales + 8 mins packed 6-bit), 128B 4-bit quants; unpack via `get_scale_min_k4(j)`, dequant `d*sc*q - dmin*m`)
- Since M5.6.1: `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_K` block layouts, `dequantize_row_*`, and `matvec_*` are also implemented in `quant.rs` with the same resident-compact representation. `Q5_0` was added after real-model validation against `SmolLM2-135M-Instruct-Q4_K_M.gguf`. `Q4_1`, `Q5_1`, `Q8_1`, `IQ*` remain unsupported.

**Representation:**
- `TensorData` enum: `F32`, `F16`, `BF16`, `Q4_0(QuantizedTensor)`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
- `QuantizedTensor { ggml_type, shape, num_elements, raw_data: Vec<u8> }` keeps quantized compact while resident
- `resident_bytes()` = raw_data.len() (e.g. 144B for 256 values Q4_K vs 1024B F32) – shows memory saving
- Runtime quantized `matvec()` uses compact block-wise kernels and bounds dequantization to block workspaces; the storage-independent reference helper uses one reusable decoded row buffer and remains outside the runtime budget ledger.
- `get_embedding()` for quantized token_embd dequantizes only the requested row.

**Memory accounting:**
- Budget accounts actual resident representation: quantized bytes + temporary block buffers, NOT full F32 expansion.
- F32 payloads read directly into final F32 storage, so both load and settled residency are 1× file bytes; no raw tensor copy coexists.
- F16/BF16 weights: decoded to F32 in RAM at load time; the budget books the true decoded residency (4 B/elem), with a 3× file-byte transient during layer load (hardened in M6.1 – see below).
- Example: Q4_K 256 elements F32 equiv 1024B, quantized resident 144B (7.1× smaller). For model with 4 layers n_embd 256 ffn 512:
  - Quantized total 1.5MB, F32 equiv 10MB
  - Budget 800KB, total quantized 1.5MB > budget, per-layer quantized 370KB fits, peak managed 429KB ≤ budget → inference succeeds with streaming
- Persistent weights (`token_embd`, `output_norm`, `output`) use actual post-decode residency for the 25% retention policy. Resident loads charge before I/O, then settle to decoded F32 bytes or compact quantized bytes; quantized persistents remain compact.

**Layer streaming integration:**
```
Layer descriptor → GgufDataSource::read_tensor() (quantized bytes) → TensorData::Q4_K/Q8_0/Q4_0 resident → quantized matvec (block dequant) → release layer
```
Entire quantized model never resident simultaneously. Layers released after compute.

**Compute backend:**
- `ComputeBackend` trait F32 `matvec` now follows the explicit ggml layout and is wired into the inference hot path (`matvec_backend` in `streaming_model.rs`): resident F32 weights use runtime-detected AVX2 (`simd.rs`) + rayon row-parallelism; quantized weights keep the compact block-wise kernels from `quant.rs`

### Usable Out-of-Core Inference

- **Streaming output:** generation exposes a text callback backed by a stateful tokenizer decoder; split UTF-8 byte tokens are buffered until displayable, EOS remains suppressed, and CLI diagnostics stay on stderr
- **No unused terminal forward:** once the final requested token is selected and emitted, RAMforge does not stream all layers again unless another token's logits are required
- **Real profiling:** `--profile` measures generation wall time, prompt/prefill, prompt/decode forward counts, logical per-tensor reads/bytes, physical GGUF reads/bytes, actual/avoided seeks, coalesced ranges/gap overhead, read-buffer reuse/growth, the GGUF read path, layer loading/compute/release, tensor construction, explicit dequantization/copies, F32 and quantized matvec, allocations, logits, sampling, callback time, token latency, and layer-cache hits/misses/evictions/current/peak residency
- **Grouped quantized copy detail:** `grouped_quantized_copy_count`, `grouped_quantized_copy_bytes`, and `grouped_quantized_copy_time` isolate grouped quantized slice-to-owned payload copies
- **Memory visibility:** `--memory-report` labels RAMforge current/peak/budget separately from Linux process RSS and system memory; MemoryBudget does not claim control over RSS or page cache
- **Capability registry:** `ramforge support` distinguishes generic GGUF inspection/planning from execution, tokenizer, and quantization support, and reports the legacy executor and forgeCORE/libllama columns separately. Legacy execution remains limited to `llama` and `qwen2`; validated forgeCORE/libllama execution covers `llama`, `qwen2`, and `gptneox`. Mistral is runnable only when represented by a validated llama-compatible GGUF; `qwen35` is explicitly inspect/plan-only. Legacy GPT-NeoX rejection names `--backend forgecore` and never switches backends implicitly.
- **Execution memory preflight:** for runnable architectures, `ramforge plan` applies the runtime’s persistent-retention, decoded-residency, and per-tensor load-transient rules to report the largest layer and a necessary managed-memory lower bound. It explicitly excludes prompt-dependent KV and activation workspaces, so it is not presented as a sufficient runtime guarantee.
- **Bounded streamed-layer cache:** recently used decoded layer representations may remain resident under an explicit byte capacity derived from the selected budget and largest-layer headroom. Every cache entry keeps its MemoryBudget charge, LRU eviction releases it exactly, and mandatory KV/activation/output workspaces can force safe eviction. Hits avoid GGUF rereads; planner capacity is an estimate and does not guarantee hits.
- **Bounded streamed-layer read coalescing:** descriptor-sorted tensors that are adjacent or separated by at most 4 KiB may share a physical read only while the full span stays at or below 64 MiB and its grouped raw-plus-resident workspace fits MemoryBudget. Arbitrary ordering and explicit tensor boundaries remain authoritative; large gaps/spans and low-headroom cases use the original individual read path. No mmap or persistent raw payload is involved.
- **Cursor-aware retained handle:** physical reads reuse the synchronized GGUF handle’s known absolute cursor. A seek is skipped only when the preceding successful read ended exactly at the next requested offset; failures invalidate the cursor and force the next seek.
- **Per-layer grouped-buffer reuse:** when a layer has multiple fully coalesced ranges and the complete scratch-plus-resident peak fits MemoryBudget, one buffer sized to the largest range is charged and reused for all ranges. If the stronger lifetime cannot fit, the existing per-range grouped path remains active; no viable model is rejected solely for this optimization.

### Real-model reference validation

A Mistral 7B Q4_K_M GGUF (about 4.37 GB of weights, represented as llama-compatible GGUF) completed a one-token out-of-core run with a 4 GiB RAMforge budget. This is a single environment-specific diagnostic result, not a performance guarantee: generation took about 409 s, read 11.70 GiB over 864 GGUF reads, loaded/released 96 layers, spent about 125 s in the GGUF read path and 282 s in layer compute, and peaked near 306.6 MiB of RAMforge-managed memory (about 189 MiB process RSS at report time). Prompt/prefill took about 272 s. The emitted text was `ikt`; execution and streaming output are validated, but model-output quality is not yet validated. Profile categories include documented overlapping subsets and must not be summed as an exclusive breakdown.

### Milestone 7.2 – Fast Float Load

- **Direct F32 I/O:** full tensors and streamed F32 ranges are read into final `Vec<f32>` storage; little-endian hosts avoid both the raw-byte intermediate and per-element decode loop
- **No destination prefill:** raw range reads append into reserved spare capacity, while direct F32 reads initialize reserved F32 storage with exact I/O; short reads remain errors
- **Endianness:** GGUF little-endian bits are already native on little-endian hosts; big-endian hosts perform an in-place normalization without a second tensor-sized allocation
- **Accounting:** F32 load charge is exactly its one owned final representation (1× file bytes); F16/BF16 stay at 3× transient and 4 B/element settled; quantized loading remains 1× compact bytes
- **Safety boundary:** the only new unsafe operations are the audited conversion of uninitialized, aligned F32 spare capacity to an exact byte destination and `set_len` after successful `read_exact`

### Milestone 7.1 – Accounting Hardening

- **Persistent startup ordering:** resident persistent weights reserve the full load transient before reading; M7.1 used F32 2×, F16/BF16 3×, and compact quantized tensors 1× (M7.2 reduces only F32 to 1×)
- **Atomic settlement:** `MemoryBudget::resize` settles a live transient charge to exact `TensorData::resident_bytes()` without an uncharged gap; read/decode/settlement failures remove the current charge, and model-startup failure rolls back earlier persistent charges
- **Resident policy:** the existing 25% threshold is applied to the representation RAMforge will actually retain (decoded F32 for F32/F16/BF16, raw compact bytes for supported quants), with checked size arithmetic
- **Hidden-state lifetime:** `forward_single_streaming` writes into a caller-owned output slice; `generate()` keeps `tmp:hidden` live for that buffer's complete lifetime instead of returning a vector past `tmp:forward`

### Milestone 6.1 – Correctness & Accounting Fixes

- **KV cache lifecycle:** repeated `generate()` calls on one engine work; failed generations release every charge they made (`clear_kv_cache()`); no stale `"kv_cache"` allocations
- **RoPE:** half-split `(x[j], x[j+head_dim/2])` convention with `theta_j = pos * base^(-2j/head_dim)` — the true llama/qwen2 rotation (was interleaved/GPT-J pairs)
- **F16/BF16 accounting:** decoded-F32 residency (4 B/elem) is what the budget books for persistent weights and settled layer charges
- **Q/K/V biases (qwen2):** loaded + charged, all-or-none validation, bias added after projection matvec (before RoPE), released with the layer; partial sets and shape mismatches are hard errors

### Milestone 6 – True Out-of-Core Integrity

- **Memory accounting:** `MemoryBudget::with_temp(name, bytes, f)` is the scoped accounting helper for transient working sets (`tmp:hidden`, `tmp:forward`, `tmp:embd_row`, `tmp:streamed_matvec`, `tmp:logits`, `tmp:sampling`) – released on success and on error. Layer tensors charge *before* reading (peak = settled prefix + per-tensor transient) and settle to exact resident bytes after construction; a failed layer load releases all its charges.
- **Cache:** `BoundedCache::insert_budgeted` charges each cached entry to the budget (`cache:{key}`), evicting LRU entries to make budget room; if nothing can be evicted, the entry is simply not cached (streaming keeps working) instead of failing or double-counting.
- **Matrix layout:** one explicit GGML/GGUF convention everywhere: `shape = [in, out]`, buffer row-major `[out][in]`, `y[o] = Σ_i W[o·in+i]·x[i]`. No orientation heuristics, no transpose fallbacks, no full-F32 dequantization of 2D weights – arity mismatches are hard errors.
- **Output projection:** single caller-owned logits buffer per `generate()` call; streamed (non-resident) output/embedding matrices are projected in budget-bounded row chunks (`min(16 MiB, available/4)`, ≥ 1 row) with per-row block decode.
- **KV / attention:** attention reads the KV history in place (no per-token prefix copies); the KV cache starts at the prompt length and grows in 256-token chunks capped at prompt+max_tokens, budget-checked with rollback on failure. No KV quantization.
- **Legacy removal:** the pre-M4 fully-resident F32 model loader (`LlamaModel`) was deleted – it violated budget integrity, guessed orientation, and duplicated the KV prefix.

## Build & Test

Cargo resolves `forge-core` from its pinned forgeCORE Git revision
`2be18b38a3416c02d064f03235defc17a16af0b1` and its lockfile; no sibling
forgeCORE source checkout is required. The native shared libraries are
supplied separately through `FORGE_LLAMA_DIR`, pointing at the pinned
llama.cpp/ggml b13531 tree (`517de4be6d22b2a9d6612a384d8d4520ba519cd5`)
with forgeCORE's **16-patch / 30-file** native series applied (patches 0001–0016;
manifest SHA-256 `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`; see forgeCORE `docs/NATIVE.md`).
The canonical sibling native tree remains the old 14-patch build; compile-recovery validation used the separated 16-patch CPU tree `/var/tmp/ramforge-native-n50-cpu16` (verified exit 0). A clean canonical 16-patch rebuild and CUDA artifact digest verification remain deferred as a separate native/hardware milestone.
Before CUDA validation run
`scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` (optionally
`--expected-sha256 HEX` for an independently rebuilt artifact) to verify the
applied source hashes, CPU libs, CUDA artifact SHA-256 (current candidate
reference `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`) and required R12.2–R12.4 procedure symbols. R12.4 model-level CUDA paged-KV is
opt-in via `ramforge kv cuda-paged-bench` (M1), `ramforge kv cuda-paged-m2`
(M2 multi-sequence/reuse/eviction/budget evidence), read-only
`ramforge kv cuda-paged-status` (R15 readiness/operational status without GPU
runtime initialization), or `InferenceService::with_cuda_paged_kv`; see
`docs/research/R12_4_CUDA_PAGED_KV/`,
`docs/research/R12_4_CUDA_PAGED_KV/M3_R14_OWNERSHIP_AND_COW.md` (M3 R14
deferred-release completion, native D2D copy, fork/shared ownership and
transactional synchronous COW, with deterministic rollback/failure-injection
coverage), `docs/research/R12_4_CUDA_PAGED_KV/M31_COW_AWARE_ADMISSION.md`
(M3.1 COW-aware admission planning and manager-boundary enforcement) and
`docs/research/R15_GPU_OPERATIONAL_RELIABILITY/`. M1/M2 evidence remains
recorded at the earlier `c7d80731...` pin; the current campaign baseline and
dependency audit are in
`docs/research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`.
`scripts/test.sh` resolves `FORGE_LLAMA_DIR`
(existing environment value, then a sibling `native/` tree, then
`/var/tmp/forge-native`), honors `FORGE_LLAMA_BUILD_DIR` (default `build`;
use `build-cuda` for CUDA-linked tests) and supplies the process-local
`LD_LIBRARY_PATH` needed by the shared libraries. When
`$FORGE_LLAMA_DIR/models/tiny-llama.gguf` exists, it also exports
`FORGE_TEST_MODEL`; an explicit caller value always wins. The script does not
modify system configuration.

```bash
# Fresh checkout: provide the patched native build, then fetch the pinned
# forgeCORE revision and build/test the workspace.
export FORGE_LLAMA_DIR=/path/to/patched-native-tree
cargo fetch --locked
cargo check --workspace --locked
scripts/test.sh --workspace --locked

# Or invoke Cargo directly with the native loader path and fixture variable:
#   LD_LIBRARY_PATH=$FORGE_LLAMA_DIR/build/bin FORGE_TEST_MODEL=... \
#     cargo test --workspace --locked

cargo fmt --all -- --check          # known pre-existing diffs; see PROJECT_STATE.md
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
```

See [docs/FORGECORE_INTEGRATION.md](docs/FORGECORE_INTEGRATION.md) for the
exact pinned revision, supported API surface, ownership boundary and the
deliberate forgeCORE upgrade procedure.

## Usage

Inspect (shows quantized types):
```bash
cargo run -p ramforge-cli -- inspect model.gguf
# Quantization summary: Q4_K: 169 tensors, F16: 121, etc.
```

Plan:
```bash
cargo run -p ramforge-cli -- plan model.gguf --ram 8G
```

Run with quantized model:
```bash
cargo run -p ramforge-cli -- run model.gguf --ram 8G --prompt "Hello" --max-tokens 32
cargo run -p ramforge-cli -- run model.gguf --ram 1G --prompt "Hello" --max-tokens 16 --verbose
cargo run -p ramforge-cli -- run model.gguf --ram 4G --prompt "Hi" --max-tokens 1 --profile --memory-report
cargo run -p ramforge-cli -- support
# Verbose shows:
# Total model weight bytes: 1500160 (1.43 MiB) quantized
# F32 equiv: 10507264 (10 MiB)
# Peak resident layer bytes: 370688 (0.35 MiB)
# Peak managed bytes: 429056 / budget 819200
# Fits check: total > budget ? true
```

Accepted `--ram` syntax: `8G`, `8GiB`, `8192M`, `512MiB`, `1.5G`, `KB`/`KiB`/`MB`/`MiB`/`GB`/`GiB`.

`MODEL` may be a single GGUF file, any shard of a standard split GGUF set, or a directory containing exactly one model. Standard `*-00001-of-0000N.gguf` shards are grouped and validated; multiple independent models in one directory are rejected instead of guessing. `inspect` reports shard count, per-shard sizes/tensor counts, total file bytes, and merged tensor types.

Chat templates declared by the GGUF are opt-in:

```bash
cargo run -p ramforge-cli -- run models/qwen2.5-1.5b-instruct-q4_0 \
  --ram 1G --prompt "What is 2+2? Answer briefly." --chat --max-tokens 16
cargo run -p ramforge-cli -- run models/qwen2.5-1.5b-instruct-q4_0 \
  --ram 1G --prompt "Explain streaming." --chat --system "Answer in one sentence."
```

Without `--chat`, the prompt is encoded as raw text, preserving the previous behavior.

Diagnostics/profile data go to stderr; `Assistant:` text streams to stdout as tokens become decodable.

**Out-of-core quantized example:**
```bash
# Synthetic Q4_K model: 4 layers, n_embd 256, ffn 512
# Total quantized 1500160 bytes (1.43 MiB), F32 equiv 10507264 (10 MiB), budget 800K
cargo run -p ramforge-cli -- run synthetic_q4k.gguf --ram 800K --prompt "hello" --max-tokens 3 --verbose
# Proves:
# total quantized > budget
# quantized resident < F32 equiv
# peak layer < total
# peak managed <= budget
# inference succeeds
```

## Project Structure

```
crates/
  ramforge-core/
    gguf.rs, model.rs, types.rs
    memory.rs – MemoryBudget, parse_memory_size
    cache.rs – BoundedCache LRU
    datasource.rs – GgufDataSource, exact range reads, split-shard virtual offsets, direct little-endian F32 reads into final storage
    model_set.rs – split-GGUF discovery, validation, merged model view
    chat_template.rs – conservative GGUF chat-template parser/renderer
    tokenizer.rs – Tokenizer from GGUF, control-token-aware encoding
    quant.rs – Q4_0, Q8_0, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K block layouts, dequant, quantized matvec (scalar, block-wise)
    tensor.rs – TensorData (F32/F16/BF16/Q4_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K), direct F32 ownership, QuantizedTensor, resident_bytes, matvec, get_embedding
  ramforge-runtime/
    accounting.rs – shared tensor load-transient formulas used by execution and planning
    backend.rs – ComputeBackend, CpuBackend (rayon threading, optional AVX2 for F32)
    ops.rs – RoPE, attention
    kv_cache.rs – KV cache explicit, budget-accounted
    layer.rs – LayerDescriptor grouping
    layer_cache.rs – bounded, budget-charged LRU cache for decoded streamed layers
    layer_read.rs – descriptor-only bounded coalesced read planning
    residency.rs – ResidencyStats
    profile.rs – optional generation timing/counter collector
    memory_report.rs – managed memory, Linux RSS, and system-memory visibility
    support.rs – architecture/tokenizer/quantization capability registry
    persistent.rs – PersistentWeight: actual resident representation ≤25% of budget, else streamed on demand
    simd.rs – AVX2/FMA F32 dot/matvec kernels, runtime detection + scalar fallback (M5.6.1)
    model.rs – LlamaConfig, validate_required_tensors
    streaming_model.rs – StreamingLlamaModel (charge-before-read + direct F32 loads), load/release layer, caller-owned final hidden + scoped tmp:forward
    inference.rs – InferenceEngine (file-backed + budget + chunk-growing KV + single logits buffer), generate()
    plan.rs – file-size planning plus executable-architecture layer-memory preflight
    sampling.rs – greedy, temperature, top-k/p
  ramforge-cli/ – inspect, plan, support, run --verbose/--profile/--memory-report
```

## Supported / Unsupported

**Legacy executor architectures:** `llama`, `qwen2` (dense). Mistral works only when represented by a validated llama-compatible GGUF architecture/tensor layout. `qwen3`, `qwen35`, `gemma`, and `phi` are inspect/plan-only registry entries.

**Validated forgeCORE/libllama architectures:** `llama`, `qwen2`, and `gptneox` (GPT-NeoX/Pythia). `gptneox` is intentionally not implemented by the legacy executor; use `--backend forgecore`. Other architectures are delegated to llama.cpp only without a RAMforge validation claim.

**Legacy tensor types:** `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` – all usable by the legacy executor

**forgeCORE/libllama tensor types:** delegated to the pinned native runtime; RAMforge has end-to-end real-model evidence for `Q4_0`, `Q4_K_M`, and `Q8_0` but does not claim a complete native type enumeration.

**Unsupported (clear error):**
- Legacy execution of `gptneox` → actionable error naming `--backend forgecore`; no implicit fallback
- Unsupported execution architectures → capability-aware error listing detected architecture, inspect/plan status for both backends, and legacy-supported architectures
- Other quantized types (Q4_1, Q5_1, Q8_1, IQ*, …) for the legacy executor → "unsupported tensor type for inference"
- Missing tensors → "missing tensor 'blk.0.attn_q.weight'"
- Budget too small → "RAM budget too small for layer..."

**CUDA build:** The default `native/build` remains CPU-only. The separate `native/build-cuda` registers CUDA and CPU; the forgeCORE adapter supports explicit CPU, GPU, or hybrid loading with native placement verification. See [GPU_ENVIRONMENT.md](docs/handoff/GPU_ENVIRONMENT.md) for validated results and reproduction commands.

## Testing

- Quantization: block size, byte size, scale handling, signed/unsigned, dequant values, truncated rejection, invalid size rejection (in `quant.rs`)
- Matvec: tiny known matrix + known vector vs expected F32 and vs reference dequant + F32 matvec, tolerance 1e-3 (in `quant.rs`)
- Layer grouping, loading, release, memory accounting, peak residency (in `layer.rs`, `streaming_model.rs`)
- Quantized layer loading: Q4_0 model, matvec zeros (in `streaming_model.rs`)
- Out-of-core F32: total > budget while inference succeeds (in `streaming_model.rs`, `inference.rs`)
- Out-of-core quantized: synthetic Q4_K model 1.5MB > 800KB budget, per-layer 370KB fits, peak managed ≤ budget, inference succeeds, quantized resident < F32 equiv (manual run + unit tests)
- Deterministic generation: tiny F32 model greedy 5 tokens deterministic (in `inference.rs`)
- Existing F32/F16/BF16 inference still works
- Direct F32 loading: ordinary-value parity, exact edge bit patterns (signed zero, finite, subnormal, infinities, NaN payloads), non-square GGML layout, exact 1× accounting, and short-read rollback
- Existing Milestone 4 streaming tests still pass
- M6 integrity proofs: scoped temp release on success/error (`memory.rs`), budgeted cache inserts/evictions (`cache.rs`), explicit ggml layout incl. non-square Q4_0/Q4_K/F32/F16 anchors and arity-error rejections (`tensor.rs`, `backend.rs`), chunked streamed output projection + too-small-budget failure (`persistent.rs`), no-copy attention vs naive reference (`ops.rs`), chunk-growing KV preserving data with exact bytes (`kv_cache.rs`), end-to-end out-of-core inference with model > budget (`inference.rs`)

The current workspace run (`cargo test --workspace --locked`) passes **628 tests, 0 failed, 42 ignored**. The ignored tests include the real-model Qwen2.5 diagnostic, the quantized microbenchmark, the opt-in GPT-NeoX integration test, cgroup enforcement, CLI enforcement, graph-trace, bounded prefetch, and the opt-in observe/active/JSON/reuse-aware/profile/prediction/observation residency checks. The cgroup and CLI enforcement tests require explicit `--ignored` execution, cgroup v2 delegation, real models, and libggml; fixture-gated tests report SKIP when their environment variables are unset. Run `scripts/test.sh --workspace --locked` to reproduce the standard invocation.

## Real-model smoke validation

`scripts/smoke-real-models.sh` accepts a single GGUF file, a split GGUF shard, or a model directory containing one model's shard set. Model files remain read-only. Each case runs in a separate process, waits for exit, checks that `MemAvailable` is above a configurable threshold (4 GiB by default), and records the exact command, exit status, `/usr/bin/time -v` facts, per-file model sizes/sha256 hashes, system memory and swap samples, GPU state, and captured output. Results are written as TSV and JSON outside the repository.

```sh
cd RAMforge
scripts/smoke-real-models.sh              # four 4 GiB smoke cases
scripts/smoke-real-models.sh --no-build   # reuse target/debug/ramforge
scripts/smoke-real-models.sh --matrix --include-7b --timeout 900
RAMFORGE_GPTNEOX_MODEL=/path/to/pythia.gguf \
  scripts/smoke-real-models.sh --include-gptneox --matrix
```

The latest opt-in matrix uses exact byte budgets `8G` = 8,589,934,592 B, `4G` = 4,294,967,296 B, `1G` = 1,073,741,824 B, and `100M` = 104,857,600 B. It keeps the prompt (`Hello`), generation length (8 tokens), greedy sampling, and backend fixed within each comparison. A controlled budget rejection is recorded without failing the suite; timeouts and signals still fail. Evidence: `/tmp/ramforge-real-model-smoke/20261025-002055`.

| Model / case | Backend | Budget | Exit | Wall | Max RSS | Managed peak | Evictions |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M Q4_K_M | legacy | 8G | 0 | 1.22 s | 132.6 MiB | 99.19 MiB | 0 |
| SmolLM2-135M Q4_K_M | legacy | 4G | 0 | 1.16 s | 132.4 MiB | 99.19 MiB | 0 |
| SmolLM2-135M Q4_K_M | legacy | 1G | 0 | 1.26 s | 132.5 MiB | 99.19 MiB | 0 |
| SmolLM2-135M Q4_K_M | legacy | 100M | 0 | 1.19 s | 111.3 MiB | 70.50 MiB | 0 |
| Qwen2.5-1.5B Q4_0 | legacy | 8G | 0 | 3.24 s | 1121.8 MiB | 1012.05 MiB | 0 |
| Qwen2.5-1.5B Q4_0 | legacy | 4G | 0 | 3.26 s | 1121.8 MiB | 1012.05 MiB | 0 |
| Qwen2.5-1.5B Q4_0 | legacy | 1G | 0 | 3.82 s | 1099.0 MiB | 1012.49 MiB | 197 |
| Qwen2.5-1.5B Q4_0 | legacy | 100M | 0 | 6.23 s | 162.5 MiB | 76.70 MiB | 222 |
| SmolLM2-135M Q4_K_M | forgecore | 4G | 0 | 0.20 s | 361.7 MiB | not exposed | n/a |
| Qwen2.5-1.5B Q4_0 | forgecore | 4G | 0 | 1.31 s | 2773.2 MiB | not exposed | n/a |
| Pythia-70M-deduped Q8_0 (GPT-NeoX) | forgecore | 8G | 0 | 0.14 s | 163.7 MiB | not exposed | n/a |
| Pythia-70M-deduped Q8_0 (GPT-NeoX) | forgecore | 4G | 0 | 0.13 s | 163.6 MiB | not exposed | n/a |
| Pythia-70M-deduped Q8_0 (GPT-NeoX) | forgecore | 1G | 0 | 0.13 s | 163.7 MiB | not exposed | n/a |
| Pythia-70M-deduped Q8_0 (GPT-NeoX) | forgecore | 100M | 0 | 0.13 s | 163.6 MiB | not exposed | n/a |
| Pythia-70M-deduped Q8_0 (GPT-NeoX) | legacy | 1G | 1 | 0.01 s | 23.1 MiB | not exposed | n/a |

- Every legacy comparison generated byte-identical stdout at all four budgets: SmolLM2 `da6b6d7d…`, Qwen2.5 `209447e5…`. The 100M Qwen run shows the budget pressure mechanism: 222 layer-cache evictions and a 76.70 MiB managed peak under 100.00 MiB. The 1G run used 197 evictions; the 4G/8G runs used none.
- The earlier GPT-NeoX forgecore runs generated byte-identical stdout (`c69c103d…`) at 8G, 4G, 1G, and 100M **without** `--enforce-ram`. That was budget-invariance, not out-of-core execution. The new enforced matrix above uses `--enforce-ram` and shows real reclaim at 1G/512M/256M.
- The GPT-NeoX legacy case is a controlled architecture rejection, classified as `unsupported-architecture` with exit 1 in 0.01 s. No weights were loaded, no OOM occurred, and no fallback happened.
- The 20B `gptneox` GGUF (13,135,032,320 B file, 13,133,230,080 tensor bytes) was executed at 8G under `--enforce-ram --no-repack`: exit 0, 7.65 GiB resident of a 12.23 GiB mapping, 54,721 limit events, no OOM kill, one token ` Paris` in 16.94 s. The 4G/1G/100M 20B cases were not run.
- Previous evidence (not re-run in this matrix): Qwen2.5-7B Q4_K_M as a two-shard set through the legacy backend at 4G, exit 0, 5:18.67 wall, 4179.6 MiB max RSS, 4086.50 MiB managed peak, 24 cached layers, 88 evictions. That result exercises split discovery and cross-shard reads, not GPT-NeoX or forgeCORE streaming.
- ForgeCore `Swaps` was 0 in every case. Its RSS includes the loader, page cache, Rust heap, and native allocations; it is not model residency. The native build is CPU-only, so none of these runs is GPU validation.
- Model inputs are unchanged; per-file sizes and SHA-256 values are recorded in `model-inventory.tsv` and each case's `model-files.tsv`.

### Chat-template evidence

`ramforge run --chat` reads `tokenizer.chat_template` from the GGUF and renders a single user message with an optional `--system` message. The interpreter is deliberately conservative: it supports the `if`/`elif`/`else`, `for`, `set`, member/index access, concatenation, comparisons, `and`/`or`/`not`, `is defined`, `tojson`, and whitespace-trimming constructs needed by the real templates tested here. Unsupported constructs fail explicitly; there is no silent model-specific fallback.

```sh
ramforge run models/qwen2.5-1.5b-instruct-q4_0 --ram 1G \
  --prompt "What is 2+2? Answer briefly." --chat --max-tokens 16 \
  --temperature 0 --verbose --memory-report
```

Result: exit 0, rendered 177-byte Qwen ChatML prompt, generated 2 tokens then EOS, output ` 4` (correct), 1:07.21 wall, max RSS 1,129,396 KiB, peak managed 1,064,027,136 B under 1 GiB, 1008 layer loads, 981 evictions. The same model with the raw non-chat prompt previously produced non-answer text; chat formatting is therefore quality evidence for this prompt. SmolLM2 also rendered its own ChatML template successfully, but its small-model output was not coherent.

A Qwen2.5-7B `--chat` run at 4G/900 s was stopped by the harness before emitting a token; prompt processing of the 177-byte ChatML prompt is too slow in the current scalar quantized path. That timeout is a performance limitation, not quality evidence, and it is not counted as a successful 7B chat validation.

### Budget-pressure eviction evidence

A separate Qwen2.5 legacy run used a budget below the model's managed footprint:

```sh
ramforge run models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --ram 768M --prompt Hello --backend legacy --max-tokens 8 \
  --temperature 0 --memory-report --profile --verbose
```

Result: exit 0, 8 tokens, 18.36 s, max RSS 869,312 KiB, peak managed
798,260,928 B (761.28 MiB) under a 805,306,368 B (768 MiB) budget, peak
resident layer 26,341,376 B (25.12 MiB), 224 layer loads, 207 layer-cache
evictions, and `Swaps: 0`. This demonstrates budget-constrained eviction, not
control of total process RSS: RSS exceeded the budget because it includes
unmanaged loader, allocator, page-cache, and workspace memory.

## Known Limitations

- Current Q4_K_M CPU inference is functional but extremely slow in the measured NAS-backed Mistral run; profiling identifies both GGUF reads and scalar quantized matvec/dequantization as major costs. Performance optimization remains measurement-driven.
- The layer cache is generation-local and strict LRU. If its complete-layer capacity is smaller than a sequential full-model working set, scan-pattern thrashing can produce few or no hits; planner capacity never guarantees hit rate.
- Read coalescing is opportunistic and bounded. Large tensors/gaps, layouts exceeding the 64 MiB span cap, or insufficient grouped-buffer headroom retain one physical read per tensor; fewer reads do not guarantee lower NAS wall time until benchmarked.
- Real-model execution and streaming are validated. Qwen2.5-1.5B produced a correct chat-templated answer (`4`) for a simple arithmetic prompt; broad numerical-quality validation across prompts and models is still incomplete.
- GPT-NeoX/Pythia is validated through forgeCORE on one 70M Q8_0 fixture (`mradermacher/pythia-70m-deduped`), including native/tokenizer parity and an independent NumPy logits check. It is not a broad GPT-NeoX quality claim. The 20B GPT-NeoX GGUF executed once at 8G under the enforced cgroup cap (one greedy token); that is a fit/mechanism result, not broad quality evidence.
- The 20B GPT-NeoX result still relies on OS demand paging, not RAMforge layer staging. The pinned loader prefaults the whole file, so load time and refault cost remain high, and the 20B model was not tested at 4G, 1G, or 100M.
- `--ram` alone is a diagnostic/planning value. `--enforce-ram` adds a cgroup v2 `memory.max` hard cap; without it, identical GPT-NeoX output at 100M and 8G is evidence of non-enforcement, not out-of-core execution. The enforced matrix above shows the difference.
- Chat templates are interpreted by a conservative Jinja subset, not a full Jinja2 engine. Unsupported filters/tests/constructs fail explicitly. `--chat` is opt-in and applies to one user message per invocation.
- Qwen2.5-7B processed real split-shard inference at 4G, but its prompt processing is very slow; a chat-templated 7B run exceeded a 900 s harness timeout before emitting a token.
- Legacy quantized inference is limited to Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K; Q4_1/Q5_1/Q8_1 and IQ* quants are not supported by the legacy executor. The forgeCORE backend delegates tensor decoding to llama.cpp.
- CPU-only: quantized matvec is scalar (block-wise dequant); F32 dot/matvec have runtime-detected AVX2 kernels and rayon row-parallelism; no GPU
- Tokenizer: SentencePiece unigram (score-based Viterbi) and BPE (gpt2/qwen2 merges); other pre-tokenizers/model families untested. Without explicit metadata, BPE defaults to no BOS and SentencePiece to BOS, matching llama.cpp.
- Persistent weights (`token_embd`, `output_norm`, `output`): resident when their actual retained representation is at most 25% of budget, otherwise streamed on demand with budget-charged bounded temps (`persistent.rs`)
- KV cache F32, no quantization, no eviction; grows chunk-wise up to prompt+max_tokens
- Minimum practical: one streamed layer plus its charge-before-read transient (quantized 1× file bytes, direct F32 1×, F16/BF16 3×) and the forward working set must fit the budget; one direct F32 output row, or one raw converted/quantized row plus its F32 decode buffer, must fit as well
- Not budget-tracked by design (documented as out of scope): tokenizer vocabulary table, thread stacks, allocator fragmentation, residency bookkeeping, and optional profiling metadata (including O(tensors) read counters)

## What is NOT Implemented

- GPU, prefetch, double buffering, async I/O
- HTTP server, MoE, speculative decoding, model downloading
- Additional quantization formats beyond Q4_0/Q5_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K; no SIMD kernels for quantized matvec (F32 AVX2 only)

## License

MIT OR Apache-2.0
