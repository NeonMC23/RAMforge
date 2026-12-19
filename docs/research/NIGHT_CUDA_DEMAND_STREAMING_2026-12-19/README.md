# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — RAMforge callback-scoped CUDA expert demand + fallback evidence

Date: `2026-12-19` (bounded five-hour campaign; started `2026-12-19T07:46Z`).
Repository: `NeonMC23/RAMforge` only (no forgeCORE/RAMforge-Studio/root-Forge
source edits; no model downloads).

## Final dependency and baseline

- **Campaign baseline RAMforge `main`:** `40f3a29422df865ac798a7335f78c32735f336fa`
  (clean; local/public remote match).
- **Verified public forgeCORE contract revision:**
  `55166f98327187c45be245c7b734e90555ab2192` — published during this campaign
  after the initial audit at `98dfd56e73ace4dd47bbe22f1877c5af538b28ca`.
  It adds additive public callback-scoped CUDA expert demand
  (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`:
  `GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`,
  `GpuExpertUploadReport`, `Context::set/clear_gpu_expert_demand_handler`) and
  native model-storage fallback/coverage observations
  (`EXPERT_FALLBACK_CONTRACT_VERSION = 1`: `ExpertFallbackObservation`,
  `Context::expert_fallback_observation`) plus additive native patch 0013
  (13-patch / 29-file native series, unchanged upstream pin `v0.5.0`
  `7fe450e...`).
- **RAMforge dependency pin updated** in `Cargo.toml`/`Cargo.lock` and
  `forgecore_dependency_contract.rs` to
  `55166f98327187c45be245c7b734e90555ab2192` after inspecting the exact
  public API/source/native tests/evidence, coordinating through the Hub and
  rebuilding the verified native toolchain
  `native-cuda-demand-55166f9` (local build directory, not committed) (13 patches verified;
  public `98dfd56` was not independently adopted before the contract landed).
- **Starting audit snapshot** at `07:52Z` found no callable callback-scoped
  CUDA demand API at public `98dfd56`; that T+30 audit is preserved in
  [`CONTRACT_AUDIT_MATRIX.md`](CONTRACT_AUDIT_MATRIX.md) with the later
  `55166f9` update section. The later forgeCORE publication was re-audited and
  integrated rather than relying on local/unpublished APIs.

## Implemented RAMforge integration

- **New module:** `crates/ramforge-runtime/src/cuda_dynamic_expert.rs` —
  `CudaDynamicExpertBridge`, `CudaDynamicExpertHandler` implementing
  `GpuExpertDemandHandler`, bounded stats/window/resource/fallback snapshots
  and `CudaDynamicExpertEvidenceSnapshot`.
  - Reuses existing `ExpertCacheManager`/`GgufDataSource`/host
    `SharedMemoryBudget` for on-demand cache/residency and pins cache windows
    per callback demand.
  - Enforces the hardware-validated scope at metadata construction: F32 routed
    `blk.<layer>.*_exps.weight` tensors only; non-F32/malformed metadata is
    rejected before any budget/device work.
  - Uses the forgeCORE callback handle for actual post-top-k demand:
    `allocate_device_buffer` -> synchronous targeted `upload_host_bytes` ->
    read-only view -> `register_expert_buffer` -> atomic
    `bind_expert_group` for every routed tensor/selected unique expert in the
    window.
  - Accounts **separately** for RAMforge device and host ledgers:
    `DeviceMemoryBudget` reservations are taken before device allocation,
    committed after native registration, finalized only after native release
    completion + owner quiescence, and cancelled on failed admission;
    transient callback host staging is charged to `SharedMemoryBudget` under
    `cuda_demand:staging:*` only during upload.
  - Explicit generation/resource tracking, in-callback failure rollback,
    stale binding-generation rejection test hook, `Cancelled` outcome path,
    deferred `NativeStreamingReleaseCompletion` polling, duplicate/unbind
    rejection, strict owner release, and zero-residue cleanup. Existing
    quiescent-boundary R12.3 `CudaExternalExpertManager` is preserved
    unchanged for explicit pre-binding use.
  - Bounded diagnostics include requested/success/failed/cancelled windows,
    cache hits/misses/bytes, callback uploads/bytes/host staging/wait ns,
    device reserved/committed/released/cancelled/outstanding/peak bytes,
    bind/unbind ops, per-resource consume/copied/placement/release states,
    native `consume_count`/`copied_bytes`, and native fallback observations
    (fallback consumptions/bytes, tracked/total experts, per-tensor counts).
  - Test hooks (not production policy): injected demand failure,
    post-bind failure, stale binding generation, corrupt upload layer, and
    max bound experts per tensor for intentional partial fallback testing.
- **Adapter:** `crates/ramforge-runtime/src/forgecore.rs` adds safe methods
  for `set/clear_gpu_expert_demand_handler` and
  `expert_fallback_observation` over public `forge-core` APIs only.
- **Service integration:** `crates/ramforge-runtime/src/inference_service.rs`
  adds `with_cuda_dynamic_expert_boundary`, `cuda_dynamic_expert_stats`, and
  `cuda_dynamic_expert_evidence`; `load` verifies bridge/model identity and
  mutual exclusion with classic/CPU dynamic expert boundaries, CPU routing
  observation and CUDA paged-KV paths; `create_session` opens model-level CUDA
  expert streaming and installs the bridge demand handler on the GPU context.

## Real RTX 3050 evidence (F32 `tiny-qwen2moe`, exact final hardware run)

`cargo test -p ramforge-runtime --test cuda_dynamic_expert_real --locked -- --ignored --nocapture --test-threads=1` -> **2 passed / 0 failed**:

- **Direct bridge (`cuda_dynamic_tiny_qwen2moe.json`):**
  - 12 real callback demand/release windows across full-binding prompt/next,
    corrupt-layer, recovery, stale-rejection, partial and recovery-full runs;
    96 callback resources registered/uploaded/bound; upload bytes and host
    staging bytes `49152`; measured targeted stream wait total ~`6.64 ms`
    (single run, not a performance claim).
  - **Native consumption:** `78` cumulative external expert consumptions with
    `native_copied_bytes_total = 0`; every bound resource in completed windows
    had `consume_count > 0`, `copied_bytes = 0`, placement
    `external_device`, direct-pointer verified and released.
  - **Parity:** GPU baseline prompt diff `0.0`, next-token diff `0.0`; CPU
    baseline prompt diff `9.6075e-6`, next-token diff `6.2045e-6`.
  - **Controlled expert change:** corrupting callback-uploaded F32 slices at
    layer 0 changed prompt logits by `0.0063600056` (proves native execution
    used callback-uploaded external data rather than model storage/caches).
  - **Fallback counters:** full binding `fallback_consumptions=0`,
    `fallback_bytes=0`, tracked routed tensors `6`, total experts `24`;
    intentional partial binding (`max_experts_per_tensor=1`) produced
    `9` native fallback consumptions / `4608` fallback bytes with per-tensor
    byte arithmetic, `6` external consumptions on bound experts and release
    callback fallback observations; a subsequent full-binding decode added
    external consumptions while leaving fallback consumption/bytes unchanged.
  - **Failure/rollback:** injected post-bind failure aborted decode with clean
    native/budget rollback (`demand_failures` recorded); stale binding
    generation rejected with rollback and `stale_binding_rejections=1`; a
    one-byte `DeviceMemoryBudget` rejected admission before any native work
    (`device_budget_rejections >=1`, resources 0, budgets 0).
  - **Accounting/cleanup:** device bytes reserved/released `49152/49152`,
    peak `4608`, outstanding `0` after every clean/failure scenario; host
    staging reserved/released `49152/49152`, peak `512`, outstanding `0`;
    before bridge close cache resident bytes were `8396288` and after close
    host budget `0`, device budget `0`; runtime owned/registered/in-flight
    bytes/ops `0`; zero native live/bound/copy residue.
- **InferenceService integration (`cuda_dynamic_service_tiny_qwen2moe.json`):**
  load/session/generate token `[8]`; `10` callback demand windows, `60`
  callback resources, `60` native consumptions, `copied_bytes=0`, fallback
  `0/0`, device and host budgets `0` after close.
- **Regression evidence on adopted pin `55166f9` + 13-patch native build:**
  - R11.8 CPU callback streaming: `dynamic_expert_real` **3/3** — tiny
    fixture exact parity/4 windows/48 consumptions/copied 0/budget 0;
    DeepSeek-Coder-V2-Lite Q4_K_M exact parity/52 windows/1872
    consumptions/copied 0/budget 0; service integration 10 windows/60
    consumptions/copied 0/budget 0.
  - R12.3 quiescent-boundary CUDA: `cuda_external_experts_real` **2/2** —
    tiny fixture 24 resources, 30 native consumptions after overwrite,
    `copied_bytes=0`, parity GPU 0.0 / CPU 9.6075e-6, overwrite diff
    `0.04974506`, replacement `[0,1]`, release `12288 -> 10240`, cleanup
    budget 0/native live 0/destroyed 24; admission/budget hardening still
    passes.
- **Workspace validation (final code + docs commit):** `cargo check
  --workspace --all-targets --locked` exit 0; `cargo clippy --workspace
  --all-targets --locked` exit 0 (pre-existing warnings only; no new warnings
  in campaign files); `cargo test --workspace --locked --lib --tests` and
  `-- --test-threads=1` **1263 passed / 0 failed / 135 ignored** across 40
  top-level result lines (standard env without model-test overrides).
  Native `native_patches.py verify-applied/verify-series` exit 0: 13 patches
  reproduce all 29 changed files. Exact commands/details in
  [`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md).

## Required explicit answers

1. **Was callback-scoped CUDA demand-time binding during active decode
   implemented?** **Yes**, in RAMforge `cuda_dynamic_expert.rs` and
   `InferenceService`, over the verified public forgeCORE callback contract.
2. **Which exact public forgeCORE revision provides the contract?**
   `55166f98327187c45be245c7b734e90555ab2192` (`CUDA_EXPERT_DEMAND_STREAMING_
   CONTRACT_VERSION=1`, `EXPERT_FALLBACK_CONTRACT_VERSION=1`, native patch
   0013); RAMforge pin updated to this revision.
3. **Was actual native external CUDA consumption proven during active decode?**
   **Yes** on RTX 3050 F32 `tiny-qwen2moe`: 12 callback windows, 78 native
   external consumptions, `copied_bytes=0`, parity `0.0` GPU, corrupt upload
   logit diff `0.00636`, zero native residue.
4. **Were fallback counters validated?** **Yes**: native `fallback_consumptions`
   / `fallback_bytes` were zero under full binding, positive under intentional
   partial binding (`9`/`4608`), per-tensor bytes matched
   `consumptions * slice_bytes`, and a subsequent full binding added external
   consumptions without increasing fallback counters.
5. **Which dtypes were actually executed on hardware?** F32 `tiny-qwen2moe` for
   CUDA callback demand on RTX 3050; CPU R11.8 real-model evidence executed
   `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` host experts. No F16/BF16/quantized
   CUDA callback execution was run; RAMforge bridge rejects non-F32 CUDA
   metadata before budget/device work, and no such claim is made.
6. **What remains forgeCORE-owned?** Native callback dispatch/timing and
   non-escaping execution handle, device allocation/views, callback-scoped H2D
   upload/stream wait, resource registry/identity/generations/leases, atomic
   bind/replace/unbind, native `MUL_MAT_ID` consumption, native fallback
   counters, release completion/retention, rollback/quarantine/safety.
7. **What remains RAMforge-owned?** Demand/cache/eviction/residency policy,
   which selected experts/tensors to admit or bind, host staging and per-device
   VRAM budgets, budget reservation/release accounting, callback-window
   lifecycle orchestration, fallback/diagnostics presentation and failure/
   cleanup policy.
8. **Is the next RAMforge integration safe to start?** The integration over the
   published F32 tiny-fixture callback contract is implemented and validated.
   Broader next work (non-fixture real F32 model, quantized/F16/BF16 CUDA
   experts, asynchronous SSD→RAM→VRAM overlap, in-flight cancellation,
   performance optimization) remains separate and must wait for explicit
   forgeCORE contract support/hardware evidence and a new coordinated milestone;
   manual validation remains **NOT TESTED**.

## Limitations / non-claims

- Scope is hardware-validated on F32 `tiny-qwen2moe` only; no non-fixture F32
  real-model callback run, no F16/BF16/quantized CUDA callback run.
- Upload is synchronous targeted H2D inside the callback (no asynchronous
  SSD→RAM→VRAM overlap, no upload-latency hiding claim).
- Callback mutations require sole active/in-flight context; no multi-threaded
  same-context/concurrent decode promise.
- Dense matrices and non-routed shared experts are not counted by fallback
  observations; fallback counters are cumulative model-lifetime counters.
- Adapter hardware test covers injected failure/stale generation/budget
  rejection; forgeCORE contract tests cover cancellation/panic/sole-context
  safety; no hardware fault injection/device-loss/performance claim.
- Manual validation: **NOT TESTED**.
