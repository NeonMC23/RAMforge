# NIGHT-DYNAMIC-EXPERT-2026-12-19 — Dynamic Expert Execution Campaign (RAMforge)

Date: `2026-12-18T23:40Z` – `2026-12-19` (five-hour bounded campaign).
Repository: `NeonMC23/RAMforge` only. Baseline `main`:
`7c65486b4287b5e17919a14625c7c0dac454134f` (clean, matching public remote).
Dependency pin: forgeCORE R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`
(`native-r1211`); **no pin change** and no forgeCORE/RAMforge-Studio/root-Forge
source edits. Public forgeCORE later observations (`c114752`, `98dfd56`) are
recorded in the Hub and handoff issue, not adopted by RAMforge.

## Objective and boundary

Advance RAMforge toward genuine dynamic expert execution over safe pinned
forgeCORE R11.8/R12.3 public APIs:

`Demand → Select → Load → Bind dynamically → Native consumption → Release`

- **Priority A (implemented, real CPU evidence):** R11.8 callback-scoped CPU
  external expert streaming over the existing RAMforge expert cache, shared
  host budget, service/model/context lifecycle and cleanup paths, with real
  `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` evidence and no pre-decode static
  binding substitute.
- **Priority B (implemented, RTX 3050 fixture evidence):** R12.3 CUDA external
  expert buffers/group binding on `tiny-qwen2moe` F32, owned at the RAMforge
  policy layer (admission, separate per-device budget, mapping, explicit
  binding/replacement policy, unbind/release orchestration, cleanup and bounded
  diagnostics). This is explicitly **quiescent-boundary external group
  binding, not callback-scoped CUDA demand-time loading**.
- **Priority C (bounded diagnostics and handoff only):** bounded evidence on
  the two implemented surfaces plus a RAMforge-owned contract handoff for
  actual gaps: https://github.com/NeonMC23/RAMforge/issues/10 (see
  [`CONTRACT_HANDOFF.md`](CONTRACT_HANDOFF.md)).
- **Deferred/non-goals preserved:** callback-scoped CUDA dynamic expert upload
  during active decode without a validated public contract, async
  SSD→RAM→VRAM overlap, new native synchronization/completion mechanisms in
  RAMforge, quantized/F16/BF16 CUDA external-expert streaming, 177B inference,
  Studio work and unrelated paged-KV expansion. No model downloads; no
  `forge-sys`/llama.cpp/ggml/CUDA FFI in RAMforge; manual validation
  **NOT TESTED**.

## Ownership and dependency facts

- **RAMforge owns:** runtime policy, expert cache/residency, host
  `SharedMemoryBudget` and per-device `DeviceMemoryBudget`, admission,
  resource-to-expert mapping, binding/replacement/unbind/release
  orchestration, lifecycle and bounded diagnostics/evidence.
- **forgeCORE owns:** native host/device allocation, buffer/view identity,
  external expert resource registration/validation, group binding/replacement,
  native `MUL_MAT_ID` consumption, copy accounting and release completion.
- **No native duplication:** RAMforge consumes only public `forge-core` APIs at
  pinned `52dd15a`; no new native sync/completion mechanisms were added in
  RAMforge.

## Priority A — R11.8 callback-scoped CPU external expert streaming

### Implementation

- `crates/ramforge-runtime/src/dynamic_expert.rs` — `DynamicExpertBridge`,
  `DynamicExpertHandler` implementing `StreamingExpertHandler`, bounded
  stats/window/resource/context snapshots, explicit fault-injection and
  corrupt-layer test hooks, `verify_dynamic_bridge_model` and
  `open_dynamic_expert_bridge`.
  - Actual post-top-k demand drives the existing `ExpertCacheManager`
    (`GgufDataSource`/async worker path), not a static pre-decode binding.
  - Resident expert slices are copied into RAMforge-charged `StreamingHostBuffer`
    allocations, registered and bound through the callback-scoped
    `StreamingExecution` handle, with no `copied_bytes` from the native path.
  - External host allocations reserve/release the same `SharedMemoryBudget`
    as cache/staging under
    `streaming_expert:unit:expert:{layer}:{expert}:resource:{id}`; budget is
    released only after successful native unregister.
  - Handler release unbinds, unregisters and releases window resources;
    injected demand failure and failure-after-bind roll back native/budget
    state and abort decode; bridge `close()` drains async workers and reports
    cancelled active windows.
- `crates/ramforge-runtime/src/forgecore.rs` — safe adapter methods for R11.8
  `set/clear_streaming_expert_demand_handler`, `streaming_state` and
  `streaming_resources`.
- `crates/ramforge-runtime/src/inference_service.rs` — opt-in
  `with_dynamic_expert_boundary`, `dynamic_expert_boundary`,
  `dynamic_expert_stats` and bounded `dynamic_expert_evidence`; model-id
  verification at load; mutual exclusion with classic R11.4 static boundary;
  explicit rejection when combined with CUDA paged KV CPU-only paths; handler
  installed at session creation.
- `crates/ramforge-runtime/tests/dynamic_expert_real.rs` — opt-in real-model
  tests for `tiny-qwen2moe`, `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` and
  `InferenceService` load/session/generate integration.

### Evidence (pinned `52dd15a`, code revision `7d13422`)

- `tiny-qwen2moe`: baseline vs dynamic logits diff `0.0` both tokens; 4 windows
  (2 MoE layers × 2 tokens); native consumptions `48`; native
  `copied_bytes=0`; 54 external resources registered/bound/unbound/unregistered;
  external bytes `27648` reserved/released/outstanding `0`; corrupt first-layer
  external buffer logit diff `1.8157e-5`; post-bind failure `demand_failures=1`,
  `external_bytes_outstanding=0`; close cancelled windows `0`; budget used
  `16784896 → 0`.
- `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M`: baseline vs dynamic logits diff
  `0.0` both tokens; 52 windows (26 MoE layers × 2 tokens); native consumptions
  `1872`; `copied_bytes=0`; 1890 external resources; external bytes
  `3610607616` reserved/released/outstanding `0`; corrupt first-layer logit
  diff `10.232242`; post-bind failure `demand_failures=1`/outstanding `0`;
  close cancelled windows `0`; budget used `284409856 → 0` (peak `322256896`).
- `InferenceService` tiny fixture: load/session/generate token `[8]`; 10
  demand windows; 60 native consumptions; `copied_bytes=0`; external bytes
  `30720` reserved/released; bounded evidence context state active/registered/
  bound `0`, no active resources; budget used `0` after close.
- Raw JSON evidence: [`results/dynamic_tiny_qwen2moe.json`](results/dynamic_tiny_qwen2moe.json),
  [`results/dynamic_deepseek_coder_v2_lite_cpu.json`](results/dynamic_deepseek_coder_v2_lite_cpu.json),
  [`results/dynamic_service_tiny_qwen2moe.json`](results/dynamic_service_tiny_qwen2moe.json).

## Priority B — R12.3 CUDA external experts (quiescent-boundary only)

### Implementation

- `crates/ramforge-runtime/src/cuda_external_experts.rs` —
  `CudaExternalExpertManager` and bounded report/snapshot types.
  - Admission is deliberately narrow to the hardware-validated scope: F32
    routed `*_exps.weight` slices with matching per-tensor metadata and shape
    bytes; non-F32 and malformed/duplicate/mismatched requests are rejected
    before native allocation.
  - Separate per-device `DeviceMemoryBudget` reservation/commit/pending-release/
    finalize lifecycle for each external slice; native owner `GpuBuffer`
    metadata/upload uses public forgeCORE GPU runtime transfer APIs.
  - Explicit quiescent-boundary `open_on_session`, `register_expert_slice`,
    atomic `bind_expert_group` replacement (expected binding generation),
    `unbind_expert_group`, quiescent in-place `write_resource_bytes`,
    `release_expert_resource` with deferred `NativeStreamingReleaseCompletion`
    polling/drain, `cleanup` and bounded native+RAMforge `snapshot`.
  - Owner buffers are released only after native destruction/quiescence and
    budget finalization; bound resources cannot be released directly; stale
    generation/budget errors leave state unchanged.
- `crates/ramforge-runtime/src/forgecore.rs` — safe adapter methods for R12.3
  `gpu_expert_streaming_open`, register/bind/unbind/release-with-completion/
  completion/resources/state/bound ids.
- `crates/ramforge-runtime/tests/cuda_external_experts_real.rs` — opt-in RTX
  3050 validation test using `tiny-qwen2moe` F32; test labels the path as
  quiescent-boundary group binding and not callback-scoped CUDA loading.

### Evidence (RTX 3050, pinned `52dd15a`, code revision `7d13422`)

- `tiny-qwen2moe` F32: 6 routed tensors / 24 resources registered; budget used
  `12288` bytes; duplicate/wrong-dtype/bound-release/stale-generation requests
  rejected; GPU baseline parity `0.0`, CPU baseline parity `9.6075e-6`;
  15 consumed resources / `30` native consumptions after in-place overwrite;
  `copied_bytes=0`; overwrite logit diff `0.04974506`; atomic replacement to
  experts `[0,1]`; explicit release of 4 resources finalized budget
  `12288 → 10240`; cleanup complete with budget `0`, native
  `live=0 bound=0 consumed=30 copied=0 destroyed=24`.
- Raw JSON evidence:
  [`results/cuda_external_experts_tiny_qwen2moe.json`](results/cuda_external_experts_tiny_qwen2moe.json).
- **Not claimed:** callback-scoped CUDA demand-time upload/binding, async
  SSD/RAM→VRAM overlap, quantized/F16/BF16 CUDA external experts, real-model
  CUDA external expert decode beyond the F32 fixture, mutable experts, fault
  injection/device-loss recovery or performance speedups.

## Validation summary

Full commands, environment, totals and remaining limitations are in
[`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md). At code
revision `7d13422`: workspace check/clippy exit 0 with no new warnings; workspace
unit/integration tests `1263 passed / 0 failed / 132 ignored` in both parallel
and serial modes (39 top-level summaries); focused real tests `dynamic_expert_real`
3/3 and `cuda_external_experts_real` 1/1. Manual validation remains
**NOT TESTED**.

## Remaining gaps and handoff

The campaign did not invent missing native capability in RAMforge. Public
forgeCORE pinned `52dd15a` does not provide callback-scoped CUDA demand-time
upload/binding during active decode, async SSD→RAM→VRAM overlap with completion
primitives safe for in-flight buffers, quantized/F16/BF16 CUDA external-expert
hardware parity guarantees, or native fallback/coverage counters when only a
subset of expert slots is externally bound. RAMforge's concrete requirements
and acceptance criteria are recorded in
[`CONTRACT_HANDOFF.md`](CONTRACT_HANDOFF.md) and
https://github.com/NeonMC23/RAMforge/issues/10; forgeCORE's proposed contract
issue https://github.com/NeonMC23/forgeCORE/issues/2 was notified. No pin
change or follow-up CUDA demand work was performed in this campaign; a future
joint milestone should start only after a validated public contract exists.
